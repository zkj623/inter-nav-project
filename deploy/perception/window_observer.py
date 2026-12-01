"""Multi-scan box observations for mapping and exploration stops."""
from dataclasses import dataclass, replace
import math
import time

import numpy as np

from .registered_boxes import discovery_region, validate_tracking_config
from .window_fitting import WindowFit, find_window_boxes, refit_window_box, suspected_lid, top_side_boxes
from .window_stream import WINDOW, WindowScanBuffer

INITIAL_POSITION_TOLERANCE = .04
INITIAL_YAW_TOLERANCE = math.radians(5.)
LOCAL_FIT_WINDOWS = (.20, .35)


@dataclass
class Measurement:
    fit: WindowFit
    support: float
    support_id: int
    end_id: int
    sensor_xy: np.ndarray
    sensor_yaw: float


class WindowTrack:
    def __init__(self, stationary_window):
        self.serial = 0
        self.anchor = None
        self.stationary_window = stationary_window
        self.clear()

    def clear(self):
        self.last = self.seed = None
        self.votes = 0

    def expire(self, now):
        if self.last is not None and now-self.last.support >= WINDOW:
            self.clear()
        if self.seed is not None and now-self.seed.support > self.stationary_window+WINDOW:
            self.clear()

    def independent_lids(self, cloud, labels, frames, row, cfg, *, chronological=False):
        # While turning, compare earlier and later scans so a moving outline
        # cannot appear at the same average pose in both groups. At rest,
        # alternating scans cover different strips of the stationary lid.
        fits = []
        if chronological:
            midpoint = (frames[0][0].captured_at + frames[-1][0].captured_at) / 2
            split = next(i for i, (f, _) in enumerate(frames) if f.captured_at >= midpoint)
            first = labels < split
        else:
            first = labels % 2 == 0
        for keep in (first, ~first):
            group = labels[keep]
            if not group.size:
                return []
            origin = frames[group[-1]][0].origin
            found = top_side_boxes(cloud[keep], group, origin, row['dimensions_m'],
                                   row['search_region'], cfg)
            if len(found) != 1:
                return []
            fits.append(found[0])
        latest = max(fits, key=lambda fit: fit.support_index)
        references = fits if self.seed is None else [*fits, self.seed.fit]
        if any(np.linalg.norm(latest.center-other.center) > INITIAL_POSITION_TOLERANCE
               or latest.angle_to(other) > INITIAL_YAW_TOLERANCE for other in references):
            return []
        return [latest]

    def search(self, cloud, labels, recent_starts, frame, row, frames, normal_start, stationary, cfg):
        if self.last is not None:
            dt = max(0., frame.captured_at-self.last.support)
            reach = cfg['association_margin_m'] + dt*cfg['max_tracking_speed_m_s']
            turn = math.radians(cfg['association_yaw_margin_deg']) + dt*cfg['max_tracking_yaw_rate_rad_s']
            # A moving box leaves several old outlines in a one-second window.
            # Prefer the newest measured outline; retain absolute scan indices for the two face stamps.
            for start, method in recent_starts:
                recent = refit_window_box(cloud[start:], labels[start:], frame.origin, row['dimensions_m'],
                                          cfg, self.last.fit, reach, turn, search_region=method == 'local_recent',
                                          confirmed=True)
                if recent:
                    return method, recent
            return 'local', refit_window_box(cloud, labels, frame.origin, row['dimensions_m'], cfg,
                                             self.last.fit, reach, turn, confirmed=True)
        paired_lids = cfg.get('any_face_top') and cfg['min_confirmations'] == 2
        if not stationary:
            # The scans are already registered in the experiment frame. Two
            # independently measured rectangles can agree while the robot turns.
            if paired_lids and self.anchor is None:
                fits = self.independent_lids(cloud, labels, frames, row, cfg, chronological=True)
                if fits:
                    return 'independent_lids', fits
            return 'wait_for_stationary_window', []
        if self.seed is not None:
            if self.votes >= cfg['min_confirmations']:
                return 'local', refit_window_box(cloud, labels, frame.origin, row['dimensions_m'], cfg,
                                                 self.seed.fit, INITIAL_POSITION_TOLERANCE, INITIAL_YAW_TOLERANCE)
            if frames[normal_start][0].frame_id <= self.seed.end_id:
                if paired_lids and self.seed.fit.surfaces.startswith('top'):
                    fits = self.independent_lids(cloud, labels, frames, row, cfg)
                    if fits:
                        return 'independent_lids', fits
                return 'await_distinct_window', []
            if frames[0][0].frame_id <= self.seed.end_id:
                # Keep every scan after the first vote: a sparse lid can need
                # more than one second to reveal both ends from a stopped pose.
                independent = next(i for i, (f, _) in enumerate(frames) if f.frame_id > self.seed.end_id)
                start = labels.searchsorted(independent)
                cloud, labels = cloud[start:], labels[start:]
        if self.anchor is not None:
            # After an occlusion the same box can be outside its startup region.
            # A different item elsewhere in that region cannot take its ID.
            return 'discovery', refit_window_box(cloud, labels, frame.origin, row['dimensions_m'], cfg,
                self.anchor, max(.08, cfg['association_margin_m']), math.radians(10.))
        return 'discovery', find_window_boxes(cloud, labels, frame.origin, row['dimensions_m'], row['search_region'], cfg)

    def update(self, match, reason, stationary, fresh, method, now, cfg):
        self.expire(now)
        if reason == 'ambiguous':
            self.clear()
        if match is None:
            if self.seed is not None:
                if stationary and reason == 'await_distinct_window':
                    return 'confirming', reason
                if not stationary:
                    self.clear()
            return ('missing' if self.last is not None else 'searching'), reason
        if self.last is not None:
            if not fresh:
                return 'missing', 'surface_evidence_expired'
            dt = match.support-self.last.support
            distance = np.linalg.norm(match.fit.center-self.last.fit.center)
            turn = match.fit.angle_to(self.last.fit)
            if (dt < 0 or distance > cfg['association_margin_m'] + dt*cfg['max_tracking_speed_m_s']
                    or turn > math.radians(cfg['association_yaw_margin_deg']) + dt*cfg['max_tracking_yaw_rate_rad_s']):
                return 'missing', 'discontinuous_fit'
            self.last = match
            self.anchor = match.fit
            return 'tracked', None
        if method == 'independent_lids' and fresh:
            self.last, self.seed = match, None
            self.anchor = match.fit
            self.serial += 1
            return 'tracked', None
        if not stationary or now-match.support > 2*WINDOW:
            self.clear()
            return 'searching', 'wait_for_stationary_window' if not stationary else 'surface_evidence_expired'
        if self.seed is not None:
            difference = abs((match.sensor_yaw-self.seed.sensor_yaw+math.pi) % (2*math.pi)-math.pi)
            same_pose = (np.linalg.norm(match.sensor_xy-self.seed.sensor_xy) <= INITIAL_POSITION_TOLERANCE
                         and difference <= INITIAL_YAW_TOLERANCE)
            consistent = (np.linalg.norm(match.fit.center-self.seed.fit.center) <= INITIAL_POSITION_TOLERANCE
                          and match.fit.angle_to(self.seed.fit) <= INITIAL_YAW_TOLERANCE)
            if not same_pose or not consistent:
                self.clear()
        # Each discovery is a whole-registry search on a disjoint window.
        # A slow result can vote only as a stationary hypothesis. Publication
        # always requires a fit whose two measured faces are still fresh.
        if method == 'discovery':
            self.seed = match
            self.votes += 1
        if self.seed is None:
            return 'searching', 'no_two_face_fit'
        if self.votes < cfg['min_confirmations']:
            return 'confirming', 'await_distinct_window'
        if not fresh or (method == 'local' and match.support_id <= self.seed.end_id):
            return 'confirming', 'await_fresh_refit'
        self.last, self.seed = match, None
        self.anchor = match.fit
        self.serial += 1
        return 'tracked', None


class WindowBoxObserver:
    def __init__(self, config, *, live=False, world_boundary=None):
        self.config = validate_tracking_config(config)
        self.world_boundary = world_boundary
        self.live = live
        self.generation = 0
        self.closed = False
        self.reset()

    def reset(self):
        self.generation += 1
        self.buffer = WindowScanBuffer(self.config)
        self.tracks = {row['id']: WindowTrack(self.config['stationary_window_s']) for row in self.config['boxes']}
        self.epoch = self.buffer.epoch
        self.last_discovery_probe = -math.inf
        self.last_delivery = self.last_error = None

    def invalidate(self, reason):
        self.buffer.clear(reason)
        for track in self.tracks.values():
            track.clear()
        self.last_error, self.last_delivery = reason, None

    def close(self):
        self.closed = True
        self.invalidate('closed')

    def publish(self, snapshot, now, sink, error=None):
        """Record the diagnostic alongside navigation, once per new result."""
        previous, previous_error = self.last_delivery, self.last_error
        if snapshot is None:
            self.invalidate(error or 'no_valid_observation')
        else:
            self.update(snapshot, now)
        if self.last_delivery is not None and self.last_delivery is not previous:
            sink.event('box_window_result', **self.last_delivery)
        elif self.last_error and self.last_error != previous_error:
            sink.event('box_window_result', detections=[], error=self.last_error)

    def update(self, snapshot, now):
        if self.closed:
            return (), None
        window = self.buffer.append(snapshot, now)
        if window is not None:
            self.evaluate(window, now)
        return (), None

    def _discover_from_history(self, window, frames, rows):
        """Use older viewpoints only for initial mapping; support must still be recent."""
        frame = frames[-1][0]
        stamp = frame.captured_at
        unlocated = [row for row in rows if row['search_region'] is not None and
                     self.tracks[row['id']].anchor is None]
        if (not self.config.get('any_face_top') or self.config['min_confirmations'] != 2 or not unlocated
                or len(window.frames) < 4 or stamp-self.last_discovery_probe < .30):
            return {}, {}, frames
        self.last_discovery_probe = stamp
        history = window.earlier_frames + window.frames
        points = np.concatenate([f.points for f, _ in history])
        sources = np.repeat(np.arange(len(history)), [len(f.points) for f, _ in history])
        offset = len(history)-len(frames)
        matches, hints = {}, {}
        for row in unlocated:
            key = row['id']
            # Compare successive viewpoints. Alternating MID-360 sweeps can
            # repeatedly sample the same strips on one half of the lid.
            fits = self.tracks[key].independent_lids(points, sources, history, row, self.config, chronological=True)
            if fits:
                index = fits[0].support_index
                if index >= offset and stamp-history[index][0].captured_at < self.config['max_age_s']:
                    matches[key] = [replace(fits[0], support_index=index-offset)]
                    continue
            hint = suspected_lid(points, sources, frame.origin, row['dimensions_m'], row['search_region'], self.config)
            if hint and hint[1] >= offset and stamp-history[hint[1]][0].captured_at < WINDOW:
                hints[key] = (hint[0], hint[1]-offset)
        return matches, hints, history if matches or hints else frames

    def evaluate(self, window, now):
        if window.epoch != self.epoch:
            for track in self.tracks.values():
                track.clear()
            self.epoch = window.epoch
            self.last_discovery_probe = -math.inf
        if window.error:
            self.last_error, self.last_delivery = window.error, None
            return
        begun = time.monotonic()
        frames = window.frames
        frame, yaw = frames[-1]
        stamp = frame.captured_at
        normal_start = next(i for i, (f, _) in enumerate(frames) if f.captured_at > stamp-WINDOW)
        still = [np.linalg.norm(f.origin[:2]-frame.origin[:2]) <= INITIAL_POSITION_TOLERANCE
                 and abs((angle-yaw+math.pi) % (2*math.pi)-math.pi) <= INITIAL_YAW_TOLERANCE for f, angle in frames]
        stationary = all(still[normal_start:])
        moving_discovery = (not stationary and self.config.get('any_face_top') and
                            all(track.anchor is None for track in self.tracks.values()))
        if not all(still) and not moving_discovery:
            # After braking, keep the whole stationary suffix even while the
            # history still includes a few scans from the previous viewpoint.
            start = normal_start
            if stationary:
                start = 1 + max(i for i, at_pose in enumerate(still) if not at_pose)
            frames = frames[start:]
            normal_start -= start
        rows = [dict(row, search_region=discovery_region(row, frame, self.world_boundary))
                for row in self.config['boxes']]
        matches, hints, evidence_frames = self._discover_from_history(window, frames, rows)
        methods = dict.fromkeys(matches, 'independent_lids')
        if window.ready or any(track.last is not None for track in self.tracks.values()):
            cloud = np.concatenate([f.points for f, _ in frames])
            labels = np.repeat(np.arange(len(frames)), [len(f.points) for f, _ in frames])
            short, recent = (sum(len(f.points) for f, _ in frames if stamp-f.captured_at > span)
                             for span in LOCAL_FIT_WINDOWS)
            recent_starts = []
            if short > recent:
                recent_starts.append((short, 'local_short'))
            if recent:
                recent_starts.append((recent, 'local_recent'))
            if normal_start:
                recent_starts.append((labels.searchsorted(normal_start), 'local_one_second'))
            for row in rows:
                key = row['id']
                if key in matches:
                    continue
                if row['search_region'] is None:
                    methods[key] = 'outside_registration_region'
                    continue
                track = self.tracks[key]
                track.expire(now)
                methods[key], matches[key] = track.search(cloud, labels, recent_starts, frame, row, frames,
                                                         normal_start, stationary, self.config)
                if self.config.get('any_face_top') and track.last is None:
                    fits = matches[key]
                    if len(fits) == 1:
                        hints[key] = (fits[0].center, fits[0].support_index)
                    elif not fits and track.seed is None and key not in hints:
                        start = labels.searchsorted(normal_start)
                        hints[key] = suspected_lid(cloud[start:], labels[start:], frame.origin, row['dimensions_m'],
                                                   row['search_region'], self.config)
        finished = now + (time.monotonic()-begun if self.live else 0.)
        detections = []
        for row in rows:
            key = row['id']
            track = self.tracks[key]
            candidates = matches.get(key, [])
            match = None
            fresh = False
            method = methods.get(key, 'filling_window')
            reason = 'no_two_face_fit' if method in ('discovery', 'local', 'local_short', 'local_recent') else method
            if len(candidates) > 1:
                reason = 'ambiguous'
            elif candidates:
                fit = candidates[0]
                conflict = any(np.linalg.norm(fit.center-other.center) < .075
                               for other_id, others in matches.items() if other_id != key for other in others)
                support_frame = frames[fit.support_index][0]
                support = support_frame.captured_at
                fresh = finished < support+self.config['max_age_s']
                long_axis = fit.long_axis_rad if fit.long_axis_rad is not None else fit.face_angle
                sides = sorted(row['dimensions_m'][:2], reverse=True)
                if self.world_boundary is not None and not self.world_boundary.contains_box(
                        fit.center, sides, long_axis, self.config['isolation_margin_m']):
                    reason = 'box_at_world_boundary'
                elif conflict:
                    reason = 'ambiguous'
                elif not fresh and (method != 'discovery' or stamp >= support+self.config['max_age_s']):
                    reason = 'surface_evidence_expired'
                else:
                    x0, x1, y0, y1 = row['search_region']
                    in_registry = x0 <= fit.center[0] <= x1 and y0 <= fit.center[1] <= y1
                    active = track.last is not None and finished-track.last.support < WINDOW
                    if active or track.anchor is not None or in_registry:
                        match = Measurement(fit, support, support_frame.frame_id, frame.frame_id, frame.origin[:2], yaw)
                    else:
                        reason = 'outside_registration_region'
            state, reason = track.update(match, reason, stationary, fresh, method, finished, self.config)
            record = dict(object_id=key, valid=state=='tracked', tracking_state=state, invalid_reason=reason,
                          track_id=(f'{self.generation}:{key}:{track.serial}' if track.last is not None else None),
                          geometry_verified=False, push_allowed=False, candidate_count=len(candidates), search=method)
            hint = hints.get(key)
            if hint is not None and not record['valid'] and reason not in ('ambiguous', 'box_at_world_boundary'):
                center, index = hint
                seen = frames[index][0].captured_at
                if seen <= finished < seen + WINDOW:
                    record['observation_candidate'] = dict(xy=center.tolist(), captured_at=seen, expires_at=seen+WINDOW)
            if state == 'tracked':
                record.update(center=[*map(float, match.fit.center), row['dimensions_m'][2]/2],
                              dimensions_m=row['dimensions_m'],
                              face_angle_rad=match.fit.face_angle, angle_period_deg=90,
                              surfaces=match.fit.surfaces, fit_residual_m=match.fit.residual, captured_at=match.support,
                              expires_at=match.support+self.config['max_age_s'])
                if match.fit.long_axis_rad is not None:
                    record['long_axis_rad'] = match.fit.long_axis_rad
            detections.append(record)
        self.last_error = None
        self.last_delivery = dict(geometry_source='window_two_faces', frame='experiment', scan_id=frame.frame_id,
                                  captured_at=stamp, fit_started_at=now, received_at=finished,
                                  window_start_at=evidence_frames[0][0].captured_at,
                                  window_scan_count=len(evidence_frames), session_id=self.generation,
                                  detections=detections)
