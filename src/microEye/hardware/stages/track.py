'''The stage path of a session, the fields of view seen along it and the places it
stopped at, in µm, to find again what was imaged (camera and laser) or viewed
(camera only).'''

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

MIN_STEP = 1.0  # µm: smaller moves are stage jitter
STOP_UPDATES = 4  # updates without a move (about 1 s) that make a stop

Mark = tuple[float, float, float, float, int]


@dataclass
class Location:
    x: float
    y: float
    z: float | None
    kind: str  # 'imaged', 'viewed' or 'added' by the user
    time: str


class StageTrack:
    '''Path points (x, y, z), marked fields of view (x, y, width, height and the
    index of the path point they were marked at, -1 when loaded) and locations.'''

    def __init__(self):
        self.path: list[tuple[float, float, float | None]] = []
        self.imaged: list[Mark] = []
        self.viewed: list[Mark] = []
        self.locations: list[Location] = []
        self._still = 0  # updates since the last move

    def update(
        self,
        x: float,
        y: float,
        z: float | None,
        fov: tuple[float, float] | None,
        laser: bool = True,
    ) -> bool:
        '''Add the position if it moved, mark its field of view, and add a
        location where it stopped.

        Parameters
        ----------
        fov : tuple[float, float] | None
            Width and height seen by the running camera; None if none runs.
        laser : bool
            True marks the field of view as imaged, False as only viewed.

        Returns
        -------
        bool
            True if anything changed.
        '''
        changed = not self.path or math.dist(self.path[-1][:2], (x, y)) >= MIN_STEP
        self._still = 0 if changed else self._still + 1
        if changed:
            self.path.append((x, y, z))
        if fov is None:
            return changed
        if self._still >= STOP_UPDATES and self._stop(x, y, z, fov, laser):
            changed = True

        marks = self.imaged if laser else self.viewed
        if not laser and any(
            abs(x - mx) < w / 2 and abs(y - my) < h / 2
            for mx, my, w, h, _ in self.imaged
        ):
            return changed  # imaged already, which counts for more
        mark = (x, y, *fov, len(self.path) - 1)
        # a new mark once it moved a quarter field: overlapping marks add nothing
        if (
            marks
            and marks[-1][2:4] == mark[2:4]
            and math.dist(marks[-1][:2], (x, y)) < min(fov) / 4
        ):
            return changed
        marks.append(mark)
        if laser:
            self.viewed = [
                m
                for m in self.viewed
                if abs(x - m[0]) >= fov[0] / 2 or abs(y - m[1]) >= fov[1] / 2
            ]
        return True

    def _stop(self, x, y, z, fov, laser) -> bool:
        for location in self.locations:
            if math.dist((location.x, location.y), (x, y)) < min(fov) / 4:
                if not laser or location.kind != 'viewed':
                    return False
                location.kind = 'imaged'
                return True
        self.add_location(x, y, z, 'imaged' if laser else 'viewed')
        return True

    def add_location(self, x: float, y: float, z: float | None, kind: str = 'added'):
        now = datetime.now().isoformat(sep=' ', timespec='seconds')
        self.locations.append(Location(x, y, z, kind, now))

    def seen_before(self, x: float, y: float, fov: tuple[float, float]) -> str | None:
        '''"imaged" or "viewed" if the field of view at x, y overlaps one marked
        before the stage came here, else None.'''
        width, height = fov
        start = len(self.path)  # the first path point of this stay
        while (
            start
            and abs(self.path[start - 1][0] - x) < width
            and abs(self.path[start - 1][1] - y) < height
        ):
            start -= 1
        for name, marks in (('imaged', self.imaged), ('viewed', self.viewed)):
            if any(
                point < start
                and abs(x - mx) < (width + w) / 2
                and abs(y - my) < (height + h) / 2
                for mx, my, w, h, point in marks
            ):
                return name
        return None

    def clear(self):
        '''Forget all but the locations the user added.'''
        self.path = []
        self.imaged = []
        self.viewed = []
        self.locations = [loc for loc in self.locations if loc.kind == 'added']
        self._still = 0

    def export(self, path: str | Path):
        data = {
            'unit': 'um',
            'path': self.path,
            'imaged': [mark[:4] for mark in self.imaged],
            'viewed': [mark[:4] for mark in self.viewed],
            'locations': [asdict(location) for location in self.locations],
        }
        Path(path).write_text(json.dumps(data), encoding='utf-8')

    def load(self, path: str | Path):
        '''Replace the track; a file that cannot be read leaves it as it was.'''
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        points = [tuple(p) for p in data.get('path', [])]
        imaged, viewed = (
            [(*mark[:4], -1) for mark in data.get(name, [])]
            for name in ('imaged', 'viewed')
        )
        locations = [Location(**location) for location in data.get('locations', [])]
        self.path, self.imaged, self.viewed = points, imaged, viewed
        self.locations, self._still = locations, 0
