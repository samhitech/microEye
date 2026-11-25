'''List of the laser presets, to apply one.'''

from microEye.hardware.lasers.presets import LaserPresets, PresetError, summary
from microEye.qt import Qt, QtWidgets

BUTTONS = QtWidgets.QMessageBox.StandardButton


class LaserPresetsWidget(QtWidgets.QGroupBox):
    def __init__(self, presets: LaserPresets):
        super().__init__('Laser Presets')
        self.presets = presets
        self._shown: list[tuple] = []

        self.table = QtWidgets.QTableWidget(0, 3)
        self.table.horizontalHeader().hide()
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().hide()
        self.table.setMinimumHeight(90)
        self.table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.table.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.SingleSelection
        )
        self.table.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.table.cellDoubleClicked.connect(lambda *_: self.apply())
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._show_menu)

        buttons = QtWidgets.QHBoxLayout()
        for text, tip, slot in (
            ('Save...', 'Save what the laser panels show as a preset', self.save),
            ('Apply', 'Apply the selected preset to the lasers', self.apply),
        ):
            button = QtWidgets.QPushButton(text)
            button.setToolTip(tip)
            button.clicked.connect(lambda *_, f=slot: f())
            buttons.addWidget(button)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.table)
        layout.addLayout(buttons)
        self.refresh()

    def refresh(self):
        '''Show the presets, and a tick at those that are applied now.'''
        self.setVisible(bool(self.presets.items or self.presets.manager.lasers))
        rows = [
            (
                '✓' if self.presets.is_applied(item) else '',
                item['name'],
                summary(item),
            )
            for item in self.presets.items
        ]
        if rows == self._shown:
            return
        self._shown = rows
        selected = self.selected()
        self.table.setRowCount(len(rows))
        for row, texts in enumerate(rows):
            for column, text in enumerate(texts):
                item = QtWidgets.QTableWidgetItem(text)
                item.setToolTip(texts[2])
                self.table.setItem(row, column, item)
        self.table.resizeColumnsToContents()
        names = [name for _, name, _ in rows]
        if selected in names:
            self.table.selectRow(names.index(selected))
        else:
            self.table.clearSelection()

    def selected(self) -> str | None:
        '''The name of the selected preset.'''
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return None
        return self.table.item(rows[0].row(), 1).text()

    def apply(self):
        preset = self.presets.find(self.selected())
        if preset is not None:
            self._try(lambda: self.presets.apply(preset), 'Apply Laser Preset')

    def save(self):
        name = self._ask_name('Save Laser Preset')
        if name is None:
            return
        if self.presets.find(name) is None or self._confirm(f'Replace "{name}"?'):
            self._try(lambda: self.presets.save(name), 'Save Laser Preset')

    def update_selected(self):
        name = self.selected()
        question = f'Replace "{name}" with what the laser panels show now?'
        if name is not None and self._confirm(question):
            self._try(lambda: self.presets.save(name), 'Update Laser Preset')

    def rename(self):
        preset = self.presets.find(self.selected())
        if preset is None:
            return
        name = self._ask_name('Rename Laser Preset', preset['name'])
        if name is None or name == preset['name']:
            return
        if self.presets.find(name) is not None:
            QtWidgets.QMessageBox.warning(
                self, 'Rename Laser Preset', f'There is a preset "{name}" already.'
            )
            return
        preset['name'] = name
        self.refresh()

    def delete(self):
        preset = self.presets.find(self.selected())
        if preset is not None and self._confirm(f'Delete "{preset["name"]}"?'):
            self.presets.items.remove(preset)
            self.refresh()

    def _show_menu(self, pos):
        if self.selected() is None:
            return
        menu = QtWidgets.QMenu(self)
        for text, slot in (
            ('Apply', self.apply),
            ('Update', self.update_selected),
            ('Rename...', self.rename),
            ('Delete', self.delete),
        ):
            menu.addAction(text).triggered.connect(lambda *_, f=slot: f())
        menu.exec(self.table.viewport().mapToGlobal(pos))

    def _ask_name(self, title: str, name: str = '') -> str | None:
        name, accepted = QtWidgets.QInputDialog.getText(
            self, title, 'Name:', text=name
        )
        return name.strip() or None if accepted else None

    def _confirm(self, question: str) -> bool:
        reply = QtWidgets.QMessageBox.question(
            self, 'Laser Presets', question, BUTTONS.Yes | BUTTONS.No, BUTTONS.No
        )
        return reply == BUTTONS.Yes

    def _try(self, action, title: str):
        try:
            action()
        except (PresetError, TypeError, ValueError) as e:  # the drivers' own checks
            QtWidgets.QMessageBox.warning(self, title, str(e))
        self.refresh()
