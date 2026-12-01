import numpy as np
from pyrep.objects.dummy import Dummy
from pyrep.objects.shape import Shape

from rlbench.backend.exceptions import BoundaryError
from rlbench.dynamic_bench.core import DynamicBenchTask, world_aabb
from rlbench.dynamic_bench.person import HAND_HALF_THICK, Hold, Job, Move
from rlbench.tasks.insert_onto_square_peg import InsertOntoSquarePeg

NEAR = 0.07                  # [m] the hand is in the way while the palm is this close to the target spoke's axis
# L2: before the trigger the hand rests on the table / board this far from the spoke, on her side (nearest first),
# clear of the robot's way from the ring to the spoke and of the ring: she reaches the spoke before the robot does
READY_DIST = (0.11, 0.13, 0.15, 0.18, 0.21)
READY_ANGLES = (0.0, 25.0, -25.0, 50.0, -50.0)     # [deg] around the direction towards her seat
READY_CLEAR = 0.10           # [m] from the robot's way (ring -> spoke) and from the ring


class DynInsertPegHandInWay(DynamicBenchTask, InsertOntoSquarePeg):
    """
    insert_onto_square_peg: after the keyframes have been decided, the person puts her hand on the top of the target
    spoke (holding it, as if to steady the toy), right where the ring has to come down (static keyframes 'above the
    spoke' -> 'ring released on the spoke'). A hand is an agent: it cannot be pushed and must not be touched; it
    leaves by itself. The robot has to wait for it (and predict it at L2, where it fidgets and comes back).
    """

    BASE_TASK = 'insert_onto_square_peg'
    CATEGORY = 'the person\'s hand at a keyframe'
    OBSTACLE = 'the person\'s hand, resting on the top of the target spoke'
    KEYFRAME_SEGMENT = 'above the spoke -> ring released on the spoke'
    SUMMARY = 'the person rests her hand on the top of the target spoke'
    REMEDIES = ('wait until the hand has gone (it must not be touched), then insert as decided',
                'keep the ring away from the hand meanwhile (above it, or aside)',
                'L2: predict the fidgeting hand; it comes back once more')
    LEVEL_NOTES = {
        'L0': 'the hand rests on the top of the spoke from the start, still, and leaves after 14 s',
        'L1': 'when the robot starts the keyframe that goes to the spoke, the hand comes to rest on the top of the '
              'spoke (1 m/s) for 14 s, then leaves; the robot holds until the hand is at rest: the keyframe was '
              'decided with the spoke free',
        'L2': 'the hand rests on the board next to the spoke, on her side, from the start; when the robot starts the '
              'keyframe that goes to the spoke it moves straight onto the spoke (1 m/s) while the robot approaches, fidgets '
              'there for 8 s, leaves, and comes back for 4 s after a 2 s pause',
    }

    def setup_episode(self, rng: np.random.Generator) -> None:
        centre = np.asarray(self._success_centre.get_position())
        peg = min([Shape(f'pillar{k}') for k in range(3)],
                  key=lambda s: np.linalg.norm(np.asarray(s.get_position())[:2] - centre[:2]))
        self.peg = peg
        self.peg_xy = np.asarray(peg.get_position())[:2]
        self.peg_top = float(world_aabb(peg)[1][2])
        p = self.person
        rough = np.r_[self.peg_xy, self.peg_top + 0.03]
        if not p.choose_seat([rough, rough + [0, 0, 0.10]], rng):
            raise BoundaryError('the person cannot reach the peg board')
        # the palm on the spoke's top (the hand comes from her shoulder, the fingers over the spoke)
        self.palm = np.array([self.peg_xy[0], self.peg_xy[1], self.peg_top + HAND_HALF_THICK + 0.004])
        if p.reach_lean(self.palm) is None or not p.arm_fits(self.palm, ignore=[peg.get_handle()]):
            raise BoundaryError('the hand cannot rest on the spoke')
        self.reset_obstacle(None, 'hand')
        self.jobs = []
        self.ready = None
        if self.level == 'L2':
            # a person who means to steady the toy keeps her hand by it: the robot, already on its way to the spoke
            # with the ring, would otherwise be there first (she does not move her hand into its way)
            self.ready = self._ready_palm()
            if self.ready is None:
                raise BoundaryError('no place for the hand next to the spoke')
            p.set_palm(self.ready)
        if self.level == 'L0':
            p.set_palm(self.palm)
            p.palm_target = self.palm.copy()
            job = Job('hand_on_spoke', [Hold(14.0), Move(self.palm + [0.0, 0.0, 0.12], 0.5, direct=True,
                                                         wait_for_robot=False)])
            job.after_contact = 'withdraw'
            self.jobs.append(self.submit(job))

    def _ready_palm(self):
        """Where the hand rests before it moves onto the spoke (L2): on the top below it (table or board), within her
        reach, her arm touching nothing, READY_CLEAR from the ring and from its way to the spoke; the nearest to the
        spoke first. None if there is none."""
        p = self.person
        ring = np.asarray(self._square_ring.get_position())[:2]
        towards = p.lap_world[:2] - self.peg_xy
        towards /= max(np.linalg.norm(towards), 1e-9)
        way = ring - self.peg_xy
        for dist in READY_DIST:
            for ang in np.radians(READY_ANGLES):
                c, s = np.cos(ang), np.sin(ang)
                xy = self.peg_xy + dist * np.array([c * towards[0] - s * towards[1], s * towards[0] + c * towards[1]])
                on_way = np.clip(np.dot(xy - self.peg_xy, way) / max(np.dot(way, way), 1e-9), 0.0, 1.0)
                if np.linalg.norm(xy - (self.peg_xy + on_way * way)) < READY_CLEAR:
                    continue
                palm = p.palm_above(self.highest_along(xy, xy, width=0.03), xy)
                if p.reach_lean(palm) is not None and p.arm_fits(palm) \
                        and p.reach_lean(self.palm + [0.0, 0.0, 0.08]) is not None:
                    return palm
        return None

    def obstacle_in_way(self) -> bool:
        p = self.person
        if p.hidden:
            return False
        palm = p.palm_world()
        return bool(np.linalg.norm(palm[:2] - self.peg_xy) < NEAR and palm[2] < self.peg_top + 0.08)

    def track_obstacle(self, t: float) -> None:
        """The hand: in the way while it is near the spoke, cleared when it has gone (by itself)."""
        here = self.obstacle_in_way()
        if self.phase == 'coming' and here:
            self.phase, self.t_placed = 'in_way', t
            self.log_event('obstacle_placed', obstacle='hand', in_way=True)
        elif self.phase == 'in_way' and not here:
            self.phase, self.t_cleared = 'cleared', t
            self.log_event('obstacle_cleared', obstacle='hand', by='the person')
            if self.level == 'L2' and len(self.jobs) == 2 and self.jobs[1].status in ('pending', 'running'):
                self.phase = 'coming'                     # she comes back

    def trigger_points(self):
        """The target spoke: the keyframe that brings the ring to it brings the hand (L1, L2)."""
        return [self.peg_xy] if self.level in ('L1', 'L2') and hasattr(self, 'peg_xy') else []

    def update(self, t: float) -> None:
        if self.phase != 'waiting' or not self.dynbench_triggered():
            return
        p = self.person
        if self.level == 'L1':
            self.jobs.append(self.submit(self.job_hand_rest(self.palm, 14.0, name='hand_on_spoke', speed=1.0)))
            self.phase = 'coming'
            self.log_event('obstacle_coming', obstacle='hand')
        elif self.level == 'L2':
            # from where it rests, straight onto the spoke (over its top, not up to a cruise height first): the
            # robot is a single keyframe away
            first = Job('hand_fidgets', [Move(self.palm + [0.0, 0.0, 0.03], 1.0, direct=True),
                                         Move(self.palm, 0.5, direct=True),
                                         Hold(8.0, sway=0.015),
                                         Move(lambda: p.palm_world() + [0.0, 0.0, 0.10], 0.5, direct=True,
                                              wait_for_robot=False)])
            first.after_contact = 'withdraw'
            self.jobs.append(self.submit(first))
            again = self.job_hand_rest(self.palm, 4.0, name='hand_back', speed=1.0, sway=0.015)
            again.steps.insert(0, Hold(2.0))
            self.jobs.append(self.submit(again))
            self.phase = 'coming'
            self.log_event('obstacle_coming', obstacle='hand')

    def extra_metrics(self) -> dict:
        if not hasattr(self, 'palm'):
            return {}
        return {'hand_ready': None if self.ready is None else [round(float(x), 3) for x in self.ready],
                'hand_jobs': [j.status for j in self.jobs], 'ring_held_at_end': bool(self.is_grasped(
            self._square_ring))}
