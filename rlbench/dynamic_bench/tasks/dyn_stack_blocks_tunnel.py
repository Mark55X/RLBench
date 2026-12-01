import numpy as np
from pyrep.objects.proximity_sensor import ProximitySensor
from pyrep.objects.shape import Shape

from rlbench.backend.conditions import DetectedSeveralCondition, NothingGrasped
from rlbench.backend.exceptions import BoundaryError
from rlbench.dynamic_bench.core import ROBOT_BASE_XY, TABLE_Z, DynamicBenchTask, robot_reachable
from rlbench.dynamic_bench.person import TABLE_HALF_Y, Hold, Job, LetGo, Move
from rlbench.tasks.stack_blocks import StackBlocks

SLIDE = 0.24                 # [m] the tunnel stands this far from the block, along its opening, before it is slid
# L2: she has her hand on its roof already and it stands closer: slid at once, it covers the block within the single
# keyframe the robot takes to get there (from the far side of the table, 0.24 m at 0.25 m/s, it came too late)
SLIDE_L2 = 0.14
SLIDE_SPEED_L2 = 0.15         # [m/s] peak: a calm slide
SLIDE_DELAY_L2 = 0.5          # [s] she starts a moment after the robot starts the keyframe
SLIDE_HOLD_L2 = 3.0           # [s] her hand stays on the roof once the tunnel is over the block
ARM_CLEAR_L2 = 0.10          # [m] her arm (and fingers) waiting on the roof, from the vertical through the block (the open
                             # gripper, 4 cm half span, plus her forearm, 4 cm, and a margin), below
ARM_CLEAR_TOP = 0.40         # [m] this height above the table: where the gripper comes down to the block
PERSON_CLEAR_L2 = 0.10       # [m] the remedy's push (start and end) from the table edge where she sits (her lap and torso
                             # are 0.10 m and more behind it: the hand keeps about 0.2 m from her)
STACK_CLEAR_L2 = 0.20        # [m] her way (the slide) from the stack, where the gripper comes from: she does not slide it
                             # while the gripper is within her keep-out distance (person.ROBOT_KEEP_OUT, 0.15 m)
INNER_HALF = (0.075, 0.055)
PUSH_FROM = (0.40, 0.64)     # [m] distance from the robot base where the gripper can start a low push comfortably


def pushable(xy) -> bool:
    d = float(np.linalg.norm(np.asarray(xy, dtype=np.float64)[:2] - ROBOT_BASE_XY))
    return PUSH_FROM[0] <= d <= PUSH_FROM[1]


def push_ok(c, d) -> bool:
    """The roof push along d (from 11.5 cm behind the tunnel's centre c, 20 cm long) starts and ends where the
    gripper can work low."""
    c, d = np.asarray(c, dtype=np.float64)[:2], np.asarray(d, dtype=np.float64)[:2]
    return pushable(c - d * 0.115) and pushable(c + d * 0.085)  # [m] half length (opening axis) / half width of the tunnel's inside, with a margin


class DynStackBlocksTunnel(DynamicBenchTask, StackBlocks):
    """
    stack_blocks with a toy tunnel of the same game on the table (the tunnel of the first DynamicDrema tests). After
    the keyframes have been decided the person, tidying up, slides the tunnel along the table and it ends up right
    over a block the robot has to grasp: the block is still there and the keyframes are still right, but the
    top-down grasp hits the roof. Only the blocks to stack have the task's colour (the other cubes of the game take
    the distractors' colours): no other block can replace the covered one. The tunnel is light (0.3 kg) and a free body: it can be slid off along its opening
    (the block stays where it is) or lifted off by a wall.
    """

    BASE_TASK = 'stack_blocks'
    # her hand rests on the roof while she slides it: touched by the robot she lifts the hand and the tunnel stays
    # where it is (carried back with the hand, it would free the block the robot is racing her for)
    CONTACT_RELEASE = True
    CATEGORY = 'keyframe target covered from above'
    OBSTACLE = 'a toy tunnel slid over a block the robot has to grasp'
    KEYFRAME_SEGMENT = 'above the block -> grasp'
    SUMMARY = 'the person slides a toy tunnel along the table and it ends up over a block the robot has to grasp'
    REMEDIES = ('slide the tunnel off along its opening, pushing its roof (the block inside stays put)',
                'lift it off by a wall and put it aside',
                'pushing it sideways drags the block along (a wall hits it)')
    LEVEL_NOTES = {
        'L0': 'the tunnel stands over a block the robot has to grasp from the start',
        'L1': 'when the robot starts the keyframe that goes to a block it grasps later (not the first; the tunnel '
              'stands on the table next to it), the person slides the tunnel over that block (peak speed 1 m/s, slide '
              '0.25 m/s); the robot holds until the tunnel is at rest: the keyframe was decided with the block free',
        'L2': 'her hand already rests on the roof of the tunnel, which stands 0.14 m from the block; when the robot '
              'starts the keyframe that goes to that block she slides it over the block after 0.5 s, calmly (0.15 '
              'm/s), and keeps her hand on its roof for 3 s before letting go; the robot does not wait',
    }

    def build_scene(self) -> None:
        self.tunnel = self.add_item('tunnel', 'toy_tunnel')

    def init_episode(self, index: int):
        descriptions = super().init_episode(index)
        # only the blocks to stack have the colour (the others take the distractors' colours, all the cubes stay):
        # the covered block cannot be swapped for another one, the tunnel has to go
        spare = self.target_blocks[self.blocks_to_stack:]
        for k, b in enumerate(spare):
            b.set_color(self.distractors[k % len(self.distractors)].get_color())
        self.register_success_conditions([
            DetectedSeveralCondition(self.target_blocks[:self.blocks_to_stack], ProximitySensor('stack_blocks_success'),
                                     self.blocks_to_stack),
            NothingGrasped(self.robot.gripper)])
        return descriptions

    def setup_episode(self, rng: np.random.Generator) -> None:
        # the block it ends up over: one the robot still has to grasp, within easy reach of the robot (it must get to
        # one end of the tunnel). L0: the first one, covered from the start. L1 / L2: a later one, so that the person,
        # who starts at once (L1) or when the robot holds its first block (L2), slides it over the block before the
        # robot gets there whatever the robot's speed. Over the first block the person and the robot would race for
        # it, and the person, who yields to a gripper coming close, would cover it only after the robot took it.
        first = 0 if self.level == 'L0' else 1
        cands = [b for b in self.target_blocks[first:self.blocks_to_stack]
                 if 0.40 <= np.linalg.norm(np.asarray(b.get_position())[:2] - ROBOT_BASE_XY) <= 0.62]
        if not cands:
            raise BoundaryError('no block to cover within easy reach of the robot')
        # L2 has more conditions on the layout (see below): every candidate block and finer directions are tried
        # (L0 / L1 keep their layouts: the first candidate, 12 directions)
        n_dir = 24 if self.level == 'L2' else 12
        self.start = None
        for covered in (cands if self.level == 'L2' else cands[:1]):
            self.covered = covered
            self.covered_index = [b.get_handle() for b in self.target_blocks].index(self.covered.get_handle())
            c = np.asarray(self.covered.get_position())
            self.over = np.array([c[0], c[1], TABLE_Z + 0.001])
            tn = self.tunnel
            p = self.person
            top = TABLE_Z + tn.height
            others = [s for s in list(self.target_blocks) + list(self.distractors)
                      if s.get_handle() != self.covered.get_handle()]
            slide = SLIDE_L2 if self.level == 'L2' else SLIDE
            for a in rng.permutation(np.linspace(0.0, 2 * np.pi, n_dir, endpoint=False)):
                u = np.array([np.cos(a), np.sin(a)])
                start = np.r_[c[:2] + u * slide, TABLE_Z + 0.001]
                # nothing else in the strip the tunnel sweeps (16 cm wide); the covered block passes through it
                seg_clear = True
                for s in others:
                    q = np.asarray(s.get_position())[:2]
                    t = np.clip(np.dot(q - c[:2], u) / slide, 0.0, 1.0)
                    if np.linalg.norm(q - (c[:2] + t * slide * u)) < 0.08 + 0.045:
                        seg_clear = False
                        break
                if not seg_clear:
                    continue
                if not (self.item_fits(tn, self.over, a) and self.item_fits(tn, start, a, gap=0.01)):
                    continue
                if not any(push_ok(c[:2], sgn * u) for sgn in (1.0, -1.0)):
                    continue
                palms = [p.palm_above(top, start[:2]), p.palm_above(top, c[:2])]
                if not p.choose_seat(palms + [palms[0] + [0, 0, 0.08]], rng):
                    continue
                if self.level == 'L2':
                    # the robot comes from the stack (it has just put a block there): her way must be clear of it
                    st = np.asarray(Shape('stack_blocks_target_plane').get_position())[:2] - c[:2]
                    k = np.clip(np.dot(st, u) / slide, 0.0, 1.0)
                    if np.linalg.norm(st - k * slide * u) < STACK_CLEAR_L2:
                        continue
                    # her hand waits on the roof: her arm must not reach over the block, where the robot comes down
                    # (it would be the obstacle before the tunnel)
                    if not self._arm_clear_of(palms[0], c[:2]):
                        continue
                    # the remedy, sliding it off along its opening, must be possible away from her: the tunnel ends up
                    # closer to her than at L1 (its start is), and a pushing hand next to her is no remedy
                    if not any(push_ok(c[:2], sgn * u) and self._away_from_person(c[:2], sgn * u)
                               for sgn in (1.0, -1.0)):
                        continue
                if all(p.arm_fits(q) for q in palms):
                    self.start, self.yaw = start, float(a)
                    break
            if self.start is not None:
                break
        if self.start is None:
            raise BoundaryError('no way to slide the tunnel over the block')
        self.reset_obstacle(tn, 'tunnel')
        tn.place(self.over if self.level == 'L0' else self.start, self.yaw)
        if self.level == 'L2' and not self.ready_in_hand(tn, 'top', lift=0.0):
            raise BoundaryError('the hand cannot rest on the tunnel')

    def _arm_clear_of(self, palm, xy) -> bool:
        """With the palm there, her arm (shoulder - elbow - palm, and the fingers beyond) keeps ARM_CLEAR_L2 from the
        vertical through xy below ARM_CLEAR_TOP above the table: the way the gripper comes down to the block."""
        p = self.person
        keep = p.palm.copy()
        try:
            p._pose_arm(p.to_person(palm))
            s, e, h = p.to_world(p.shoulder(p.lean)), p.to_world(p.elbow), p.palm_world()
        finally:
            p._pose_arm(keep)
        tip = h + 0.10 * (h - e) / max(np.linalg.norm(h - e), 1e-9)        # the fingers, along the forearm
        for a, b in ((s, e), (e, h), (h, tip)):
            for q in a + np.linspace(0.0, 1.0, 15)[:, None] * (b - a):
                if q[2] < TABLE_Z + ARM_CLEAR_TOP and np.linalg.norm(q[:2] - xy) < ARM_CLEAR_L2:
                    return False
        return True

    def _away_from_person(self, c, d) -> bool:
        """The roof push along d (push_ok's: from 11.5 cm behind the centre c to 8.5 cm past it) keeps PERSON_CLEAR_L2
        from the table edge she sits at."""
        side = self.person.side
        return all(TABLE_HALF_Y - side * q[1] >= PERSON_CLEAR_L2 for q in (c - d * 0.115, c + d * 0.085))

    def obstacle_in_way(self) -> bool:
        tn = self.tunnel
        if tn.hidden or tn.state != 'passive' or self.is_grasped(tn.shape) or tn.tilt() > np.radians(20):
            return False
        f = tn.frame()
        local = f[:3, :3].T @ (np.asarray(self.covered.get_position()) - f[:3, 3])
        return bool(abs(local[0]) < INNER_HALF[0] + 0.03 and abs(local[1]) < INNER_HALF[1])

    def trigger_points(self):
        """The block the tunnel covers: its keyframe (above it, or its grasp) brings the tunnel (L1, L2)."""
        return [self.over[:2]] if self.level in ('L1', 'L2') and hasattr(self, 'over') else []

    def update(self, t: float) -> None:
        if self.phase != 'waiting':
            return
        if not self.dynbench_triggered():
            return
        if self.level == 'L1':
            self.start_obstacle(self.job_slide(self.tunnel, self.over[:2], name='tunnel_slid', speed=1.0,
                                               slide_speed=0.25))
        elif self.level == 'L2':
            # her hand is on the roof already: after a moment she slides it, calmly, and keeps the hand on it for a
            # while before she lets go
            p, tn = self.person, self.tunnel
            end = p.palm_above(tn.top_z(), self.over[:2])
            self.start_obstacle(Job('tunnel_slid', [
                Hold(SLIDE_DELAY_L2), Move(end, SLIDE_SPEED_L2, direct=True), Hold(SLIDE_HOLD_L2), LetGo(),
                Move(lambda: p.palm_world() + [0.0, 0.0, 0.10], 0.5, direct=True, wait_for_robot=False)]))

    def extra_metrics(self) -> dict:
        if not hasattr(self, 'start'):
            return {}
        return {'covered_block': self.covered.get_name(),
                'tunnel_upright': bool(self.tunnel.tilt() < np.radians(20))}
