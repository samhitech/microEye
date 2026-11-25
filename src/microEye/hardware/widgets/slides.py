import logging
import math

from microEye.hardware.stages.manager import Axis, StageManager, Units
from microEye.hardware.stages.track import StageTrack
from microEye.hardware.widgets.locations import LocationsDialog
from microEye.qt import (
    QAction,
    QApplication,
    Qt,
    QtCore,
    QtGui,
    QtWidgets,
    Signal,
    getOpenFileName,
    getSaveFileName,
)

logger = logging.getLogger(__name__)

UM_PER_PIXEL = 100  # slide pixels are 0.1 mm
DEFAULT_FOV = (100.0, 100.0)  # µm
ARROW_GAP = 40  # screen pixels travelled between two track arrows
ARROW_SIZE = 8  # screen pixels

SLIDES = {
    'sticky-Slide VI 0.4': {
        'width': 755,  # pixels (1 pixel = 0.1 mm)
        'height': 255,  # pixels (1 pixel = 0.1 mm)
        'channels': [
            # Each channel is defined by (x, y, width, height)
            # x, y are the top-left corner of the channel rectangle
            # rounded: (rx, ry) for rounded corners
            # If rounded is not provided, corners are not rounded
            # Coordinates are in pixels (1 pixel = 0.1 mm)
            {'id': 1, 'rect': (152 - 19, 37, 38, 180.5), 'rounded': (38 / 2, 38 / 2)},
            {
                'id': 2,
                'rect': (152 + 90 - 19, 37, 38, 180.5),
                'rounded': (38 / 2, 38 / 2),
            },
            {
                'id': 3,
                'rect': (152 + 180 - 19, 37, 38, 180.5),
                'rounded': (38 / 2, 38 / 2),
            },
            {
                'id': 4,
                'rect': (152 + 270 - 19, 37, 38, 180.5),
                'rounded': (38 / 2, 38 / 2),
            },
            {
                'id': 5,
                'rect': (152 + 360 - 19, 37, 38, 180.5),
                'rounded': (38 / 2, 38 / 2),
            },
            {
                'id': 6,
                'rect': (152 + 450 - 19, 37, 38, 180.5),
                'rounded': (38 / 2, 38 / 2),
            },
        ],
    },
    'μ-Slide VI 0.1': {
        'width': 755,  # pixels (1 pixel = 0.1 mm
        'height': 255,  # pixels (1 pixel = 0.1 mm)
        'channels': [
            # Each channel is defined by (x, y, width, height)
            # x, y are the top-left corner of the channel rectangle
            # rounded: (rx, ry) for rounded corners
            # If rounded is not provided, corners are not rounded
            # Coordinates are in pixels (1 pixel = 0.1 mm)
            {'id': 1, 'rect': (152 - 5, 37, 10, 180.5), 'rounded': (5, 5)},
            {
                'id': 2,
                'rect': (152 + 90 - 5, 37, 10, 180.5),
                'rounded': (5, 5),
            },
            {
                'id': 3,
                'rect': (152 + 180 - 5, 37, 10, 180.5),
                'rounded': (5, 5),
            },
            {
                'id': 4,
                'rect': (152 + 270 - 5, 37, 10, 180.5),
                'rounded': (5, 5),
            },
            {
                'id': 5,
                'rect': (152 + 360 - 5, 37, 10, 180.5),
                'rounded': (5, 5),
            },
            {
                'id': 6,
                'rect': (152 + 450 - 5, 37, 10, 180.5),
                'rounded': (5, 5),
            },
        ],
    },
    'sticky-Slide 8 Well': {
        'width': 755,  # pixels (1 pixel = 0.1 mm)
        'height': 255,  # pixels (1 pixel = 0.1 mm)
        'channels': [],
    },
    'sticky-Slide 18 Well': {
        'width': 755,  # pixels (1 pixel = 0.1 mm)
        'height': 255,  # pixels (1 pixel = 0.1 mm)
        'channels': [],
    },
}
SLIDES['μ-Slide VI 0.4'] = SLIDES['sticky-Slide VI 0.4'].copy()

for y in (71.5, 183.5):
    for x in (190 + i * 125 for i in range(4)):
        SLIDES['sticky-Slide 8 Well']['channels'].append(
            {
                'id': len(SLIDES['sticky-Slide 8 Well']['channels']) + 1,
                'rect': (x - 106.5 / 2, y - 94.1 / 2, 106.5, 94.1),
                'rounded': False,
            }
        )

for y in (53, 127.5, 202):
    for x in (175 + i * 81 for i in range(6)):
        SLIDES['sticky-Slide 18 Well']['channels'].append(
            {
                'id': len(SLIDES['sticky-Slide 18 Well']['channels']) + 1,
                'rect': (x - 61 / 2, y - 57 / 2, 61, 57),
                'rounded': False,
            }
        )


def _pen(color: str, width: int = 1) -> QtGui.QPen:
    '''A pen of the same width on screen at any zoom.'''
    pen = QtGui.QPen(QtGui.QColor(color), width)
    pen.setCosmetic(True)
    return pen


class ChannelSignals(QtCore.QObject):
    selected = Signal(int)  # channel_id


class ChannelItem(QtWidgets.QGraphicsPathItem):
    def __init__(self, path, channel_id):
        super().__init__(path)
        self.channel_id = channel_id
        self.signals = ChannelSignals()
        self.setBrush(QtGui.QBrush(QtGui.QColor('lightblue')))
        self.setPen(_pen('#444444'))
        # self.setFlag(self.GraphicsItemFlag.Itemis, True)
        self.is_selected = False

        # draw id
        font = QtGui.QFont()
        font.setPointSize(10)
        self.text_item = QtWidgets.QGraphicsTextItem(str(channel_id), self)
        self.text_item.setDefaultTextColor(QtGui.QColor('black'))
        self.text_item.setZValue(1)

    def set_selected(self, selected):
        self.is_selected = selected
        color = 'orange' if selected else 'lightblue'
        pen = '#A35A00' if selected else '#444444'
        self.setBrush(QtGui.QBrush(QtGui.QColor(color)))
        self.setPen(_pen(pen))

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.signals.selected.emit(self.channel_id)
        super().mousePressEvent(event)

    def contains_point(self, point: QtCore.QPointF):
        return self.path().contains(point)

    @property
    def center(self):
        '''Return the center point of the channel in pixels relative to the slide.'''
        return self.path().boundingRect().center()


class SlideWidget(QtWidgets.QGraphicsView):
    channel_selected = Signal(int, float, float)  # channel_id, center_x, center_y

    INFO_HEIGHT = 30  # pixels

    def __init__(self, slide: str = None, parent=None):
        """
        A widget to visualize a slide with channels and a movable position cross.

        **Notes:**
        - that the coordinate system has (0,0) at the top-left corner,
          with x increasing to the right and y increasing downwards.
        - The position cross can be updated using the `set_current_position` method.
        - Dimensions and positions are in pixels and converted to mm based on a scale
          factor of 1 pixel = 0.1 mm.

        Parameters
        ----------
        slide : str
            The type of slide to visualize. Supported types are:
            - 'sticky-Slide VI 0.4'
            - 'μ-Slide VI 0.4'
            - 'μ-Slide VI 0.1'
        """
        super().__init__(parent)
        self._scene = QtWidgets.QGraphicsScene()
        self.setScene(self._scene)
        self.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)

        if slide not in SLIDES:
            slide = 'sticky-Slide VI 0.4'  # Default slide

        self._slide = slide
        self.channels: dict[int, ChannelItem] = {}
        self.current_pos = QtCore.QPointF(self.slide_width / 2, self.slide_height / 2)
        self.selected_channel_id = None

        self._swap_xy = False
        self._invert_x = False
        self._invert_y = False

        self.track = StageTrack()
        # (a main camera runs, a laser is on, the field of view in µm or None)
        self.imaging_state = lambda: (False, False, None)  # set by miEye
        self._show_track = True
        self._show_viewed = True
        self._zoomed = False  # by the wheel: a resize must not refit the slide
        self._pan_last: QtCore.QPoint | None = None  # while the middle button is down
        self._seen: str | None = None  # 'imaged' or 'viewed' before, at this spot
        self._position: tuple[float, float, float | None] | None = None  # in µm
        self._locations: LocationsDialog | None = None  # made on first use
        self._origin = (0.0, 0.0)  # stage centre in µm
        self._track_items: list[QtWidgets.QGraphicsItem] = []

        self._draw_slide()
        self._draw_info_bar()
        self._draw_channels()

        self._make_actions()
        self.toolbar = self._make_toolbar()  # placed above the view by miEye

        # context menu
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._show_context_menu)

    def _make_actions(self):
        '''The actions shared by the toolbar and the context menu.'''

        def action(text, slot, tip='', checkable=False):
            new = QAction(text, self)
            new.setCheckable(checkable)
            new.setToolTip(tip or text)
            new.triggered.connect(lambda *_: slot())
            return new

        self._slide_menu = QtWidgets.QMenu('Select Slide', self)
        self._slide_menu.setToolTip('Select the type of slide to visualize.')
        self._slide_actions = {}
        for key in sorted(SLIDES):
            self._slide_actions[key] = action(
                key, lambda k=key: self._set_slide(k), checkable=True
            )
            self._slide_menu.addAction(self._slide_actions[key])

        self._show_action = action(
            'Show Track', self._toggle_show_track, checkable=True
        )
        self._viewed_action = action(
            'Show Viewed',
            self._toggle_show_viewed,
            'Show the fields of view seen without a laser',
            checkable=True,
        )
        self._track_menu = QtWidgets.QMenu('Track', self)
        self._track_menu.setToolTip(
            'The stage path; fields of view are shaded while a camera runs: dark '
            'with a laser on (imaged), light without (viewed).'
        )
        self._track_menu.addActions([
            self._show_action,
            self._viewed_action,
            action('Clear Track', self._clear_track),
            action('Export Track...', self._export_track),
            action('Load Track...', self._load_track),
        ])

        self._fit_action = action('Fit Slide', self._fit)
        self._locations_action = action('Locations...', self._show_locations)
        self._add_location_action = action(
            'Add Location',
            self._add_location,
            'Add the current stage position to the locations',
        )
        self._update_actions()

    def _update_actions(self):
        for key, action in self._slide_actions.items():
            action.setChecked(key == self._slide)
        self._show_action.setChecked(self._show_track)
        self._viewed_action.setChecked(self._show_viewed)

    def _make_toolbar(self) -> QtWidgets.QToolBar:
        toolbar = QtWidgets.QToolBar()
        toolbar.addActions([
            self._fit_action,
            self._locations_action,
            self._add_location_action,
            self._show_action,
            self._viewed_action,
        ])
        for text, menu in (('Track', self._track_menu), ('Slide', self._slide_menu)):
            button = QtWidgets.QToolButton()
            button.setText(text)
            button.setToolTip(menu.toolTip())
            # the split style: qdarktheme draws an instant popup's arrow under the text
            button.setPopupMode(
                QtWidgets.QToolButton.ToolButtonPopupMode.MenuButtonPopup
            )
            button.clicked.connect(button.showMenu)
            button.setMenu(menu)
            toolbar.addWidget(button)
        return toolbar

    def _show_context_menu(self, pos):
        menu = QtWidgets.QMenu(self)
        menu.setToolTipsVisible(True)
        menu.addMenu(self._slide_menu)

        swap_action = menu.addAction('Swap X/Y')
        swap_action.setCheckable(True)
        swap_action.setChecked(self._swap_xy)
        swap_action.setToolTip(
            'Swap the X and Y cordinates to match the stage orientation.'
        )
        swap_action.triggered.connect(self._toggle_swap_xy)

        invert_x_action = menu.addAction('Invert X')
        invert_x_action.setCheckable(True)
        invert_x_action.setChecked(self._invert_x)
        invert_x_action.triggered.connect(self._toggle_invert_x)
        invert_x_action.setToolTip('Invert the X coordinate to match the stage.')

        invert_y_action = menu.addAction('Invert Y')
        invert_y_action.setCheckable(True)
        invert_y_action.setChecked(self._invert_y)
        invert_y_action.triggered.connect(self._toggle_invert_y)
        invert_y_action.setToolTip('Invert the Y coordinate to match the stage.')

        menu.addMenu(self._track_menu)
        menu.addActions([
            self._locations_action,
            self._add_location_action,
            self._fit_action,
        ])
        # Show the menu at the cursor position
        menu.exec(self.mapToGlobal(pos))

    def _toggle_swap_xy(self):
        self._swap_xy = not self._swap_xy
        self._draw_track()

    def _toggle_invert_x(self):
        self._invert_x = not self._invert_x
        self._draw_track()

    def _toggle_invert_y(self):
        self._invert_y = not self._invert_y
        self._draw_track()

    def _toggle_show_track(self):
        self._show_track = not self._show_track
        self._update_actions()
        self._draw_track()

    def _toggle_show_viewed(self):
        self._show_viewed = not self._show_viewed
        self._update_actions()
        self._draw_track()

    def _add_location(self):
        if self._position is None:
            logger.warning('No stage position to add to the locations.')
            return
        self.track.add_location(*self._position)
        self._show_locations()  # shows that it was added
        self._locations.refresh()

    def _show_locations(self):
        if self._locations is None:
            self._locations = LocationsDialog(
                self.track, lambda: self._position, parent=self
            )
        self._locations.show()
        self._locations.raise_()

    def _track_changed(self):
        self._draw_track()
        if self._locations is not None:
            self._locations.refresh()

    def _clear_track(self):
        self.track.clear()
        self._track_changed()

    def _export_track(self):
        path, _ = getSaveFileName(self, 'Export Track', filter='JSON files (*.json)')
        if path:
            self.track.export(path)

    def _load_track(self):
        path, _ = getOpenFileName(self, 'Load Track', filter='JSON files (*.json)')
        if not path:
            return
        try:
            self.track.load(path)
        except (OSError, ValueError, TypeError, AttributeError) as e:
            logger.error('Cannot load the track %s: %s', path, e)
        self._track_changed()

    def wheelEvent(self, event):
        self.setTransformationAnchor(
            QtWidgets.QGraphicsView.ViewportAnchor.AnchorUnderMouse
        )
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        self._zoomed = True  # before scaling: its scroll bars resize the view
        self.scale(factor, factor)
        self._draw_marks()

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.MiddleButton:
            super().mousePressEvent(event)
            return
        self._pan_last = event.pos()
        self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        if self._pan_last is None:
            super().mouseMoveEvent(event)
            return
        delta = event.pos() - self._pan_last
        self._pan_last = event.pos()
        for bar, moved in (
            (self.horizontalScrollBar(), delta.x()),
            (self.verticalScrollBar(), delta.y()),
        ):
            bar.setValue(bar.value() - moved)

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.MouseButton.MiddleButton:
            super().mouseReleaseEvent(event)
            return
        self._pan_last = None
        self.viewport().unsetCursor()

    def _set_slide(self, slide: str):
        if slide not in SLIDES:
            raise ValueError(f'Unsupported slide type: {slide}')
        self._slide = slide
        self._update_actions()
        self._draw_channels()
        self._fit()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not self._zoomed:
            self._fit()

    def _fit(self):
        self._zoomed = False
        self.fitInView(
            0,
            0,
            self.slide_width,
            self.slide_height,
            Qt.AspectRatioMode.KeepAspectRatio,
        )
        self._draw_marks()

    @property
    def slide_width(self):
        return SLIDES[self._slide]['width']

    @property
    def slide_height(self):
        return SLIDES[self._slide]['height']

    @property
    def center(self):
        '''Return the center point of the slide in pixels.'''
        return QtCore.QPointF(self.slide_width / 2, self.slide_height / 2)

    def _draw_slide(self):
        slide_path = QtGui.QPainterPath()
        slide_path.addRect(0, 0, self.slide_width, self.slide_height)
        slide_item = QtWidgets.QGraphicsPathItem(slide_path)
        slide_item.setPen(_pen('black'))
        slide_item.setBrush(QtGui.QBrush(QtGui.QColor('darkgray')))
        self._scene.addItem(slide_item)

    def _draw_info_bar(self):
        # Draw a bar at the bottom with slide info
        info_path = QtGui.QPainterPath()
        info_path.addRect(
            0, self.slide_height, self.slide_width, SlideWidget.INFO_HEIGHT
        )
        info_item = QtWidgets.QGraphicsPathItem(info_path)
        info_item.setPen(_pen('black'))
        info_item.setBrush(QtGui.QBrush(QtGui.QColor('#222222')))
        self._scene.addItem(info_item)
        # Add text
        font = QtGui.QFont()
        font.setPointSize(10)
        self._label = QtWidgets.QGraphicsTextItem('')
        self._label.setDefaultTextColor(QtGui.QColor('white'))
        self._label.setFont(font)
        self._scene.addItem(self._label)

        self._update_info_bar()

    def _update_info_bar(self):
        if self._position is None:
            stage_info = 'No XY Stage'
        else:
            # the position just read: reading it again would ask the device
            x, y, _ = self._position
            stage_info = (
                f'X: {x:.6f} μm '
                f'Y: {y:.6f} μm | '
                f'(dX: {x - self._origin[0]:.6f} μm, '
                f'dY: {y - self._origin[1]:.6f} μm)'
            )
        if self._seen:
            stage_info += f' | {self._seen} before'

        self._label.setPlainText(stage_info)

        self._label.setPos(
            (self.slide_width - self._label.boundingRect().width()) / 2,
            self.slide_height
            + (SlideWidget.INFO_HEIGHT - self._label.boundingRect().height()) / 2,
        )

    def _draw_marks(self):
        '''The marks that keep their size on screen: redrawn when the zoom changes.'''
        self._draw_center_cross()
        self._draw_track()
        self._draw_position_cross()

    def _add_cross(self, at: QtCore.QPointF, arm: float, radius: float, color: str):
        '''A cross and a circle, `arm` and `radius` in screen pixels.'''
        zoom = self.transform().m11()
        arm, radius = arm / zoom, radius / zoom
        x, y, pen = at.x(), at.y(), _pen(color, 2)
        return [
            self._scene.addLine(x - arm, y, x + arm, y, pen),
            self._scene.addLine(x, y - arm, x, y + arm, pen),
            self._scene.addEllipse(
                x - radius, y - radius, 2 * radius, 2 * radius, pen
            ),
        ]

    def _draw_center_cross(self):
        # Remove previous cross if exists
        if hasattr(self, 'center_cross_items'):
            for item in self.center_cross_items:
                self._scene.removeItem(item)
        self.center_cross_items = self._add_cross(self.center, 24, 8, '#444444')

    def _draw_position_cross(self):
        # Remove previous cross if exists
        if hasattr(self, 'pos_cross_items'):
            for item in self.pos_cross_items:
                self._scene.removeItem(item)
        color = 'red' if self._seen == 'imaged' else 'blue'
        self.pos_cross_items = self._add_cross(self.current_pos, 18, 6, color)
        for item in self.pos_cross_items:
            item.setZValue(2)  # above the track

    def _draw_channels(self):
        self._remove_channels()

        for channel_def in SLIDES[self._slide]['channels']:
            rect_x, rect_y, rect_w, rect_h = channel_def['rect']

            rounded = channel_def.get('rounded', False)

            path = QtGui.QPainterPath()
            # Channel body
            if isinstance(rounded, (list, tuple)) and len(rounded) == 2:
                rx, ry = rounded
                path.addRoundedRect(
                    rect_x,
                    rect_y - rect_w / 2,
                    rect_w,
                    rect_h + rect_w,
                    rx,
                    ry,
                )  # Rounded corners
            else:
                path.addRect(rect_x, rect_y, rect_w, rect_h)

            channel = ChannelItem(path, channel_id=channel_def['id'])
            channel.text_item.setPos(
                rect_x + rect_w / 2 - channel.text_item.boundingRect().width() / 2,
                rect_y + rect_h / 2 - channel.text_item.boundingRect().height() / 2,
            )
            channel.signals.selected.connect(self._on_channel_selected)
            self._scene.addItem(channel)
            self.channels[channel.channel_id] = channel

        self._draw_marks()
        self._update_channel_highlight()

    def _remove_channels(self):
        for channel in self.channels.values():
            channel.signals.selected.disconnect(self._on_channel_selected)
            self._scene.removeItem(channel)
        self.channels.clear()
        self.selected_channel_id = None

    def _to_scene(self, dx: float, dy: float) -> QtCore.QPointF:
        '''A distance from the stage centre, in slide pixels, in the scene.'''
        if self._swap_xy:
            dx, dy = dy, dx
        if self._invert_x:
            dx = -dx
        if self._invert_y:
            dy = -dy
        return self.center + QtCore.QPointF(dx, dy)

    def _from_scene(self, point: QtCore.QPointF) -> tuple[float, float]:
        '''The inverse of `_to_scene`.'''
        offset = point - self.center
        dx, dy = offset.x(), offset.y()
        if self._invert_x:
            dx = -dx
        if self._invert_y:
            dy = -dy
        return (dy, dx) if self._swap_xy else (dx, dy)

    def _stage_to_scene(self, x: float, y: float) -> QtCore.QPointF:
        '''A stage position in µm in the scene.'''
        return self._to_scene(
            (x - self._origin[0]) / UM_PER_PIXEL, (y - self._origin[1]) / UM_PER_PIXEL
        )

    def _draw_track(self):
        '''The path with direction arrows and the fields of view seen along it.'''
        for item in self._track_items:
            self._scene.removeItem(item)
        self._track_items = []
        if not self._show_track or not self.track.path:
            return

        viewed = self.track.viewed if self._show_viewed else []
        for marks, shade in (
            (viewed, QtGui.QColor(255, 255, 255, 120)),
            (self.track.imaged, QtGui.QColor(0, 0, 0, 90)),
        ):
            area = QtGui.QPainterPath()
            area.setFillRule(Qt.FillRule.WindingFill)  # overlaps stay filled
            for x, y, width, height, _ in marks:
                if self._swap_xy:
                    width, height = height, width
                centre = self._stage_to_scene(x, y)
                w, h = width / UM_PER_PIXEL, height / UM_PER_PIXEL
                area.addRect(centre.x() - w / 2, centre.y() - h / 2, w, h)
            no_pen = QtGui.QPen(Qt.PenStyle.NoPen)
            self._track_items.append(
                self._scene.addPath(area, no_pen, QtGui.QBrush(shade))
            )

        line = QtGui.QPainterPath()
        points = [self._stage_to_scene(x, y) for x, y, _ in self.track.path]
        line.moveTo(points[0])
        for point in points[1:]:
            line.lineTo(point)

        # arrows keep their size on screen; at most one per move, on its middle
        zoom = self.transform().m11()
        gap, size = ARROW_GAP / zoom, ARROW_SIZE / zoom
        travelled = gap  # the first move gets one
        for a, b in zip(points, points[1:], strict=False):
            dx, dy = b.x() - a.x(), b.y() - a.y()
            length = math.hypot(dx, dy)
            travelled += length
            if length == 0 or travelled < gap:
                continue
            travelled = 0
            ux, uy = dx / length * size / 2, dy / length * size / 2
            x, y = (a.x() + b.x()) / 2, (a.y() + b.y()) / 2
            line.moveTo(x - ux - uy, y - uy + ux)
            line.lineTo(x + ux, y + uy)
            line.lineTo(x - ux + uy, y - uy - ux)

        # black stands out on every channel and slide colour
        self._track_items.append(self._scene.addPath(line, _pen('black', 2)))
        for item in self._track_items:
            item.setZValue(1)

    def set_current_position(self, x, y, pixels: bool = True):
        if not pixels:
            x /= 100  # Convert micrometers to pixels
            y /= 100
        at = self._to_scene(x - self.center.x(), y - self.center.y())

        x = max(0, min(self.slide_width, at.x()))
        y = max(0, min(self.slide_height, at.y()))

        self.current_pos = QtCore.QPointF(x, y)
        self._draw_position_cross()
        self._update_channel_highlight()
        self._update_info_bar()

    def _on_channel_selected(self, channel_id):
        self.selected_channel_id = channel_id
        channel = self.channels.get(channel_id)
        if channel is None:
            return

        x, y = self._from_scene(channel.center)

        self.channel_selected.emit(channel_id, x, y)

        stage = StageManager.instance().xy_stage()

        if stage is None:
            return

        x = Units.convert(
            x,
            Units.SLIDES_PIXELS,
            stage.get_unit(Axis.X),
        ) + stage.get_center(Axis.X)

        y = Units.convert(
            y,
            Units.SLIDES_PIXELS,
            stage.get_unit(Axis.Y),
        ) + stage.get_center(Axis.Y)

        # yes no dialog to move stage to channel center
        reply = QtWidgets.QMessageBox.question(
            self,
            'Move Stage',
            f'Move stage to center of channel {channel_id}?'
            f'\nX: {x} {stage.get_unit(Axis.X).suffix()},'
            f' Y: {y} {stage.get_unit(Axis.Y).suffix()}',
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.No,
        )

        if reply == QtWidgets.QMessageBox.StandardButton.Yes:
            # Move the stage to the center of the channel
            StageManager.instance().move_absolute(x, y)

        self._update_channel_highlight()

    def _update_channel_highlight(self):
        for _, channel in self.channels.items():
            # Highlight if selected or if current position is inside
            inside = channel.contains_point(self.current_pos)
            # selected = channel_id == self.selected_channel_id
            channel.set_selected(inside)

    def update_position(self):
        '''Update the position cross and the track from the stage position.'''
        stage = StageManager.instance().xy_stage()
        if stage is None:
            return

        if Axis.X not in stage.axes or Axis.Y not in stage.axes:
            return

        def um(value: float, axis: Axis) -> float:
            return Units.convert(value, stage.get_unit(axis), Units.MICROMETERS)

        x, y = um(stage.x, Axis.X), um(stage.y, Axis.Y)
        origin = (
            um(stage.get_center(Axis.X), Axis.X),
            um(stage.get_center(Axis.Y), Axis.Y),
        )
        if origin != self._origin:
            self._origin = origin
            self._draw_track()
        z_stage = StageManager.instance().z_stage()
        z = None
        if z_stage is not None and Axis.Z in z_stage.axes:
            # the last known z: z_stage.z reads the device with some drivers
            z = Units.convert(
                z_stage.get_position(Axis.Z),
                z_stage.get_unit(Axis.Z),
                Units.MICROMETERS,
            )

        self._position = x, y, z
        running, laser_on, fov = self.imaging_state()
        fov = fov or DEFAULT_FOV
        self._seen = self.track.seen_before(x, y, fov)
        if self.track.update(x, y, z, fov if running else None, laser_on):
            self._track_changed()

        self.set_current_position(
            (x - self._origin[0]) / UM_PER_PIXEL + self.center.x(),
            (y - self._origin[1]) / UM_PER_PIXEL + self.center.y(),
            pixels=True,
        )

    def get_config(self) -> dict:
        return {
            'slide': self._slide,
            'swap_xy': self._swap_xy,
            'invert_x': self._invert_x,
            'invert_y': self._invert_y,
            'show_track': self._show_track,
            'show_viewed': self._show_viewed,
        }

    def load_config(self, config: dict):
        slide = config.get('slide', self._slide)
        self._set_slide(slide)

        self._swap_xy = config.get('swap_xy', self._swap_xy)
        self._invert_x = config.get('invert_x', self._invert_x)
        self._invert_y = config.get('invert_y', self._invert_y)
        self._show_track = config.get('show_track', self._show_track)
        self._show_viewed = config.get('show_viewed', self._show_viewed)
        self._update_actions()
        self._draw_track()


# Example usage
if __name__ == '__main__':
    app = QApplication([])

    widget = SlideWidget()
    widget.setWindowTitle('μ-Slide VI 0.4 Geometry Example')
    widget.resize(800, 400)
    widget.show()

    # Example: update position cross after 2 seconds

    def move_cross():
        widget.set_current_position(152 + 90 * 2, 100)

    QtCore.QTimer.singleShot(5000, move_cross)

    app.exec()
