import csv
import logging
import os
from collections import defaultdict

import numpy as np

from PIL import Image, ImageDraw, ImageFont

import genesis as gs
from genesis.options.recorders import (
    CSVFile as CSVFileWriterOptions,
    NPZFile as NPZFileWriterOptions,
    VideoFile as VideoFileWriterOptions,
)
from genesis.utils.video_encoder import VideoEncoder

from .base_recorder import Recorder
from .plotters import BasePlotter
from .recorder_manager import register_recording

LOGGER = logging.getLogger(__name__)

# Gap in pixels between the overlays of a video frame, and between them and the edges of the frame
OVERLAY_MARGIN = 16
# The labels of a video frame: the size of their font and the padding of their box in pixels, and the colors of the box,
# its border and the text, in the style of the HUD plots (see plotters.py)
LABEL_FONT_SIZE = 16
LABEL_PADDING = 6
LABEL_BOX_COLOR = (14, 18, 26, 190)
LABEL_BORDER_COLOR = (68, 86, 114, 255)
LABEL_TEXT_COLOR = (232, 238, 248, 255)


class BaseFileWriter(Recorder):
    """
    Base class for file writers.

    """

    @gs.assert_unbuilt
    def build(self):
        super().build()

        os.makedirs(os.path.abspath(os.path.dirname(self._options.filename)), exist_ok=True)
        self._initialize_writer()

    def _get_filename(self):
        return self._options.filename

    def _initialize_writer(self):
        pass


@register_recording(VideoFileWriterOptions)
class VideoFileWriter(BaseFileWriter):
    encoder: "VideoEncoder | None"

    @gs.assert_unbuilt
    def build(self):
        self.encoder = None
        for overlay in self._options.overlays:
            if not isinstance(overlay, BasePlotter):
                gs.raise_exception(
                    f"[{type(self).__name__}] An overlay is a plot that 'scene.add_recorder' returns, got {overlay!r}."
                )

        # Left fractional on purpose: the sampling period is not a whole number of frames per second in general, and
        # rounding it would make the video drift from the pace it was sampled at.
        if self._options.fps is None:
            self.fps = 1.0 / (self._steps_per_sample * self._manager._step_dt)
        else:
            self.fps = self._options.fps

        super().build()

    def _initialize_writer(self):
        self.encoder = VideoEncoder(
            self._get_filename(),
            self.fps,
            name=self._options.name,
            codec=self._options.codec,
            bitrate=self._options.bitrate,
            codec_options=self._options.codec_options,
            is_threaded=True,
        )

    def _get_frame(self):
        frame = super()._get_frame()
        # The images of a sequence or a stack side by side, the first one on the left
        is_tiled = not isinstance(frame, np.ndarray) or frame.ndim == 4
        tiles_width = [tile.shape[1] for tile in frame] if is_tiled else [frame.shape[1]]
        n_tiles = len(tiles_width)
        if is_tiled:
            frame = np.concatenate(frame, axis=1)
        # The overlays of the top corners start below the labels
        labels_bottom = 0
        if self._options.labels:
            if len(self._options.labels) != n_tiles:
                gs.raise_exception(
                    f"[{type(self).__name__}] {len(self._options.labels)} labels for frames of {n_tiles} images."
                )
            if frame.ndim != 3:
                gs.raise_exception(f"[{type(self).__name__}] Labels are written on color frames [H, W, RGB] alone.")
            # The boxes and the texts are drawn on a transparent layer, then composited over the frame
            image = Image.fromarray(frame).convert("RGBA")
            layer = Image.new("RGBA", image.size)
            draw = ImageDraw.Draw(layer)
            font = ImageFont.load_default(size=LABEL_FONT_SIZE)
            tiles_start = np.cumsum([0, *tiles_width[:-1]])
            for tile_start, label in zip(tiles_start, self._options.labels):
                x = tile_start + OVERLAY_MARGIN + LABEL_PADDING
                y = OVERLAY_MARGIN + LABEL_PADDING
                _, _, right, bottom = draw.textbbox((x, y), label, font=font)
                draw.rectangle(
                    (x - LABEL_PADDING, y - LABEL_PADDING, right + LABEL_PADDING, bottom + LABEL_PADDING),
                    fill=LABEL_BOX_COLOR,
                    outline=LABEL_BORDER_COLOR,
                )
                draw.text((x, y), label, font=font, fill=LABEL_TEXT_COLOR)
                labels_bottom = max(labels_bottom, bottom + LABEL_PADDING)
            frame = np.array(Image.alpha_composite(image, layer).convert("RGB"))
        if not self._options.overlays:
            return frame
        if frame.ndim != 3:
            gs.raise_exception(f"[{type(self).__name__}] Overlays are blended into color frames [H, W, RGB] alone.")
        # The frame may be a view of a buffer its source reuses, which the blending leaves untouched
        if not is_tiled and not self._options.labels:
            frame = frame.copy()
        frame_height, frame_width = frame.shape[:2]
        alpha = self._options.overlay_alpha
        corners = self._options.overlay_corner
        if isinstance(corners, str):
            corners = (corners,) * len(self._options.overlays)
        # The overlays sharing a corner are stacked from it
        offsets = {corner: (labels_bottom if corner.startswith("top") else 0) + OVERLAY_MARGIN for corner in corners}
        for overlay, corner in zip(self._options.overlays, corners):
            offset = offsets[corner]
            is_top = corner.startswith("top")
            is_left = corner.endswith("left")
            # The opacity of each pixel of the plot scales that of the overlay, a translucent panel letting the frame
            # show through
            image = overlay.get_image_array(with_alpha=True)
            height, width = image.shape[:2]
            if offset + height + OVERLAY_MARGIN > frame_height or width + 2 * OVERLAY_MARGIN > frame_width:
                gs.raise_exception(
                    f"[{type(self).__name__}] The overlays do not fit in frames of {frame_width}x{frame_height} pixels."
                )
            y = offset if is_top else frame_height - offset - height
            x = OVERLAY_MARGIN if is_left else frame_width - OVERLAY_MARGIN - width
            region = frame[y : y + height, x : x + width]
            pixels_alpha = alpha / 255.0 * image[..., 3:]
            region[:] = pixels_alpha * image[..., :3] + (1.0 - pixels_alpha) * region
            offsets[corner] = offset + height + OVERLAY_MARGIN
        return frame

    def process(self, data, cur_time):
        # The copy is unconditional, which is what lets the frame be encoded asynchronously while the caller is free to
        # reuse its own buffer.
        self.encoder.write(data.copy())

    def cleanup(self):
        try:
            self.encoder.close()
        except gs.GenesisException as e:
            # Cleaning up carries on regardless, since this runs while every recorder of the scene is being stopped
            # and a video failing to encode must not leave the others open. The encoding error was already reported.
            gs.logger.warning(f"{e}")

    @property
    def run_in_thread(self) -> bool:
        # Encoding already happens on the encoder's own thread, whose queue is bounded and blocks the producer rather
        # than growing without limit or dropping the oldest frame.
        return False


@register_recording(CSVFileWriterOptions)
class CSVFileWriter(BaseFileWriter):
    def _initialize_writer(self):
        self.wrote_data = False
        self.file_handle = open(self._get_filename(), "w", encoding="utf-8", newline="")
        self.csv_writer = csv.writer(self.file_handle)

    def _sanitize_to_list(self, value):
        if isinstance(value, np.ndarray):
            return value.reshape((-1,)).tolist()
        elif isinstance(value, (int, float, bool, np.generic)):
            return [value]
        elif isinstance(value, (list, tuple)):
            return value
        else:
            gs.raise_exception(f"[{type(self).__name__}] Unsupported data type: {type(value)}")

    def process(self, data, cur_time):
        row_data = [cur_time]
        if isinstance(data, dict):
            for value in data.values():
                row_data.extend(self._sanitize_to_list(value))
        else:
            row_data.extend(self._sanitize_to_list(data))

        if not self.wrote_data:  # write header
            header = ["timestamp"]
            if self._options.header:
                header.extend(self._options.header)
            else:
                if isinstance(data, dict):
                    for key, val in data.items():
                        if hasattr(val, "__len__"):
                            header.extend([f"{key}_{i}" for i in range(len(self._sanitize_to_list(val)))])
                        else:
                            header.append(key)
                else:
                    header.extend([f"data_{i}" for i in range(1, len(row_data))])
            if len(header) != len(row_data):
                gs.raise_exception(f"[{type(self).__name__}] header length does not match data length.")
            self.csv_writer.writerow(header)

        self.wrote_data = True
        self.csv_writer.writerow(row_data)
        if self._options.save_every_write:
            self.file_handle.flush()

    def cleanup(self):
        if self.file_handle:
            if self.wrote_data:
                self.file_handle.close()
                (gs.logger or LOGGER).info(f'[CSVFileWriter] Saved to ~<"{self._get_filename()}">~.')
            else:
                self.file_handle.close()
                os.remove(self._get_filename())  # delete empty file

    @property
    def run_in_thread(self) -> bool:
        return True


@register_recording(NPZFileWriterOptions)
class NPZFileWriter(BaseFileWriter):
    @gs.assert_unbuilt
    def build(self):
        self.all_data: dict[str, list] = defaultdict(list)

        super().build()

    def process(self, data, cur_time):
        self.all_data["timestamp"].append(cur_time)
        if isinstance(data, dict):
            for key, value in data.items():
                assert isinstance(value, (int, float, bool, list, tuple, np.ndarray, np.generic))
                self.all_data[key].append(value)
        else:
            self.all_data["data"].append(np.asarray(data))

    def cleanup(self):
        filename = self._get_filename()
        if self.all_data["timestamp"]:  # at least one data point was collected
            try:
                np.savez_compressed(filename, **self.all_data)
            except ValueError as error:
                (gs.logger or LOGGER).warning(f"NPZFileWriter: saving as dtype=object due to ValueError: {error}")
                np.savez_compressed(filename, **{k: np.array(v, dtype=object) for k, v in self.all_data.items()})
            (gs.logger or LOGGER).info(
                f'[NPZFileWriter] Saved data with keys {list(self.all_data.keys())} to ~<"{filename}">~.'
            )
            self.all_data.clear()

    @property
    def run_in_thread(self) -> bool:
        return True
