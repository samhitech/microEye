'''Named laser settings (state, current or power, relay) that are applied together.'''

import logging
from collections.abc import Iterator

from microEye.hardware.lasers.io_matchbox import CombinerLaserWidget, LaserSwitches
from microEye.hardware.lasers.io_params import LaserState, MB_Params
from microEye.hardware.lasers.io_single_laser import SingleMatchBox
from microEye.hardware.lasers.laser_relay import RelayParams

logger = logging.getLogger(__name__)

OFF = LaserState.OFF.value


class PresetError(Exception):
    '''A preset cannot be saved or applied; the text says why.'''


class LaserLine:
    '''One line of a laser panel: a MatchBox, or a combiner's `switch`.'''

    def __init__(
        self,
        panel: SingleMatchBox | CombinerLaserWidget,
        switch: LaserSwitches | None = None,
    ):
        self.panel = panel
        self.switch = switch
        self.wavelength = int(switch.wavelength if switch else panel.wavelength)
        self.unit = 'mA' if switch else 'mW'

    @property
    def key(self) -> tuple[str, int]:
        '''The laser's serial number and the line's number (0: a MatchBox).'''
        index = self.switch.index if self.switch else 0
        return self.panel.Laser.Serial.strip(), index

    @property
    def connected(self) -> bool:
        return self.panel.Laser.isOpen()

    @property
    def state(self) -> str:
        if self.switch:
            return self.switch.state.value
        return self.panel.get_param_value(MB_Params.STATE)

    @property
    def shown(self) -> float:
        '''The current or power in the panel, sent or not.'''
        return self.panel.get_param_value(
            self.switch.CURRENT if self.switch else MB_Params.POWER
        )

    @property
    def sent(self) -> float:
        '''The current or power last sent.'''
        laser = self.panel.Laser
        if self.switch:
            return laser.sent_currents.get(self.switch.index, 0)
        # none sent yet: the setting the laser reports
        return laser.S_Power if laser.sent_power is None else laser.sent_power

    @property
    def maximum(self) -> float:
        laser = self.panel.Laser
        return laser.Max[self.switch.index - 1] if self.switch else laser.Max_Power

    def send(self, value: float):
        '''Show `value` and send it.'''
        laser = self.panel.Laser
        if self.switch:
            value = int(value)
            self.panel.get_param(self.switch.CURRENT).setValue(value)
            laser.SetCurrent(self.switch.index, value)
        else:
            self.panel.get_param(MB_Params.POWER).setValue(value)
            laser.SetPower(value)
        if self.sent != value:
            raise PresetError(f'{self} refused {value:g} {self.unit}.')

    def set_state(self, state: str):
        '''Show `state` and send it, also when it was shown already.'''
        param = self.panel.get_param(
            self.switch.STATE if self.switch else MB_Params.STATE
        )
        if param.value() != state:
            param.setValue(state)  # its change sends it
        elif self.switch:
            self.switch.laser_state_changed(param, state)
        else:
            self.panel.laser_state_changed()

    def __str__(self) -> str:
        return f'{self.wavelength} nm ({self.panel})'


def laser_lines(panels: list) -> Iterator[LaserLine]:
    for panel in panels:
        if isinstance(panel, SingleMatchBox):
            yield LaserLine(panel)
        elif isinstance(panel, CombinerLaserWidget):
            for switch in panel._laserSwitches:
                yield LaserLine(panel, switch)


def check_relay(states: list[tuple[LaserLine, str]]):
    '''The relay has one mode per wavelength and ON, then F1, then F2 wins.'''
    modes = {}
    for line, state in states:
        if state == OFF or line.wavelength <= 0:
            continue
        first, mode = modes.setdefault(line.wavelength, (line, state))
        if mode != state:
            raise PresetError(
                f'The relay has one mode per wavelength, but {first} is {mode} and '
                f'{line} is {state}.'
            )


def summary(preset: dict) -> str:
    on = sorted(
        (line for line in preset['lines'] if line['state'] != OFF),
        key=lambda line: line['wavelength'],
    )
    texts = [
        f'{line["wavelength"]} {line["value"]:g} {line["unit"]} {line["state"]}'
        for line in on
    ]
    if preset['alex']:
        texts.append('ALEX')
    return ', '.join(texts) or 'all off'


def is_preset(preset) -> bool:
    '''Whether a loaded entry has everything a preset needs.'''
    try:
        return bool(
            isinstance(preset['name'], str)
            and isinstance(preset['alex'], bool)
            and 0 <= preset['hold'] <= 1000
            and preset['lines']
            and all(
                isinstance(line['serial'], str)
                and isinstance(line['index'], int)
                and isinstance(line['wavelength'], int)
                and isinstance(line['unit'], str)
                and line['state'] in LaserState.get_list()
                and line['value'] >= 0
                for line in preset['lines']
            )
            and summary(preset)
        )
    except (KeyError, TypeError, ValueError):
        return False


class LaserPresets:
    '''The presets of a `manager` with `lasers` (the panels) and `laser_relay`.'''

    def __init__(self, manager):
        self.manager = manager
        self.items: list[dict] = []

    def load(self, items: list):
        self.items = [item for item in items if is_preset(item)]
        if len(self.items) != len(items):
            logger.warning('%d laser presets not loaded.', len(items) - len(self.items))

    def find(self, name: str) -> dict | None:
        return next((item for item in self.items if item['name'] == name), None)

    def lines(self) -> list[LaserLine]:
        return list(laser_lines(self.manager.lasers))

    def connected(self) -> dict[tuple[str, int], LaserLine]:
        lines = [line for line in self.lines() if line.connected]
        keys = {line.key: line for line in lines}
        if len(keys) != len(lines) or any(not serial for serial, _ in keys):
            raise PresetError('Two lasers share a serial number, or one has none.')
        return keys

    def save(self, name: str):
        '''Store what the panels of the connected lasers show, as `name`.'''
        connected = self.connected()
        if not connected:
            raise PresetError('No laser is connected.')
        check_relay([(line, line.state) for line in self.lines()])
        relay = self.manager.laser_relay.get_config()
        preset = {
            'name': name,
            'alex': relay['alex'],
            'hold': relay['hold'],
            'lines': [
                {
                    'serial': serial,
                    'index': index,
                    'wavelength': line.wavelength,
                    'state': line.state,
                    'value': line.shown,
                    'unit': line.unit,
                }
                for (serial, index), line in connected.items()
            ],
        }
        old = self.find(name)
        if old is None:
            self.items.append(preset)
        else:
            self.items[self.items.index(old)] = preset

    def apply(self, preset: dict):
        '''
        Apply a preset; connected lasers that are not in it go off. Everything is
        checked before the first command. Off comes first and on last, after the
        relay, so no laser is on with another preset's current or relay mode.
        '''
        connected = self.connected()
        wanted = {(line['serial'], line['index']): line for line in preset['lines']}
        for key, line in wanted.items():
            found = connected.get(key)
            if found is None or found.wavelength != line['wavelength']:
                raise PresetError(
                    f'The {line["wavelength"]} nm laser of {key[0]} is not connected.'
                )
            if not 0 <= line['value'] <= found.maximum:
                raise PresetError(
                    f'{found} allows up to {found.maximum:g} {found.unit}, not '
                    f'{line["value"]:g}.'
                )
        states = []  # of every line, also the ones that are not connected
        for line in self.lines():
            if not line.connected:
                states.append((line, line.state))
            else:
                states.append((line, wanted.get(line.key, {'state': OFF})['state']))
        check_relay(states)

        changes = [(line, state) for line, state in states if line.connected]
        for line, state in changes:
            if state == OFF:
                line.set_state(OFF)
        for key, line in wanted.items():
            connected[key].send(line['value'])

        relay = self.manager.laser_relay
        relay.view.set_param_value(RelayParams.ALEX, preset['alex'])
        relay.view.set_param_value(RelayParams.HOLD, preset['hold'])
        if relay.isOpen():
            modes = ''.join(
                f'L{(line.switch or line.panel).wavelength}{state}'
                for line, state in states
            )
            relay.sendCommand(relay.getCommand(modes))
        else:
            logger.warning('The relay is not connected: its modes were not sent.')

        for line, state in changes:
            if state != OFF:
                line.set_state(state)
        logger.info('Laser preset "%s" applied.', preset['name'])

    def is_applied(self, preset: dict) -> bool:
        '''Whether the lasers and the relay were last sent this preset.'''
        try:
            connected = self.connected()
        except PresetError:
            return False
        wanted = {(line['serial'], line['index']): line for line in preset['lines']}
        if not wanted.keys() <= connected.keys():
            return False
        for key, line in connected.items():
            target = wanted.get(key, {'state': OFF})
            if line.state != target['state']:
                return False
            if line.state != OFF and line.sent != target['value']:
                return False
        relay = self.manager.laser_relay
        config = relay.get_config()
        if (config['alex'], config['hold']) != (preset['alex'], preset['hold']):
            return False
        return (
            not relay.isOpen()
            or relay.lastCommand == self.manager._laser_relay_settings()
        )
