'''Window listing the places the stage stopped at, to move back to one.'''

import math
from collections.abc import Callable

from microEye.hardware.stages.manager import StageManager, Units
from microEye.hardware.stages.track import StageTrack
from microEye.qt import QtWidgets

COLUMNS = ('Time', 'Kind', 'X [µm]', 'Y [µm]', 'Z [µm]')


class LocationsDialog(QtWidgets.QDialog):
    '''Locations of `track`; `current` gives the stage's (x, y, z) in µm or None.'''

    def __init__(
        self,
        track: StageTrack,
        current: Callable[[], tuple | None],
        parent: QtWidgets.QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle('Locations')
        self.resize(480, 320)
        self._track = track
        self._current = current
        self._shown: list[tuple] = []

        self.table = QtWidgets.QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.table.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.table.cellDoubleClicked.connect(lambda *_: self.move_to())

        buttons = QtWidgets.QHBoxLayout()
        for text, tip, slot in (
            ('Move To', 'Move X and Y to the selected location', self.move_to),
            ('Add Current', 'Add the current stage position', self.add_current),
            ('Remove', 'Remove the selected locations', self.remove),
        ):
            button = QtWidgets.QPushButton(text)
            button.setAutoDefault(False)  # Enter must not press one of them
            button.setToolTip(tip)
            button.clicked.connect(lambda *_, f=slot: f())
            buttons.addWidget(button)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.table)
        layout.addLayout(buttons)

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh()

    def refresh(self):
        rows = []
        for loc in self._track.locations:
            z = '' if loc.z is None else f'{loc.z:.3f}'
            rows.append((loc.time, loc.kind, f'{loc.x:.3f}', f'{loc.y:.3f}', z))
        if not self.isVisible() or rows == self._shown:
            return
        self._shown = rows
        self.table.setRowCount(len(rows))
        for row, texts in enumerate(rows):
            for column, text in enumerate(texts):
                item = QtWidgets.QTableWidgetItem(text)
                self.table.setItem(row, column, item)
        self.table.resizeColumnsToContents()

    def _selected(self) -> list[int]:
        rows = self.table.selectionModel().selectedRows()
        return sorted(index.row() for index in rows)

    def move_to(self):
        rows = self._selected()
        stage = StageManager.instance().xy_stage()
        if len(rows) != 1 or stage is None:
            return
        location = self._track.locations[rows[0]]
        text = f'Move the stage to X {location.x:.3f} µm, Y {location.y:.3f} µm?'
        current = self._current()
        if current is not None:
            distance = math.dist(current[:2], (location.x, location.y))
            text += f'\nThat is {distance:.1f} µm away. Z does not move.'
        answers = QtWidgets.QMessageBox.StandardButton
        reply = QtWidgets.QMessageBox.question(
            self, 'Move Stage', text, answers.Yes | answers.No, answers.No
        )
        if reply == answers.Yes:
            StageManager.instance().move_absolute(
                location.x, location.y, unit=Units.MICROMETERS
            )

    def add_current(self):
        current = self._current()
        if current is not None:
            self._track.add_location(*current)
            self.refresh()

    def remove(self):
        for row in reversed(self._selected()):
            del self._track.locations[row]
        self.refresh()
