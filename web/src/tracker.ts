import type { Detection } from "./protocol";

export type Candidate = Omit<Detection, "id"> & { score: number };
type Box = Detection["bbox"];
type Track = { id: number; box: Box; velocity: Box; time: number };

function overlap(a: Box, b: Box) {
  const area = (x: Box) => Math.max(0, x[2] - x[0]) * Math.max(0, x[3] - x[1]);
  const common = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]))
    * Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  return common / Math.max(1e-12, area(a) + area(b) - common);
}

export class Tracker {
  private next = 1;
  private tracks: Track[] = [];

  update(detections: Candidate[], time: number): Detection[] {
    this.tracks = this.tracks.filter((track) => time - track.time <= 1);
    const ids = new Map<Candidate, number>();
    const used = new Set<number>();
    const high = detections.filter((d) => d.score >= 0.4);
    const low = detections.filter((d) => d.score >= 0.15 && d.score < 0.4);

    // MoveNet emits at most six candidates. Exact one-to-one assignment by
    // candidate bitmask keeps matching small without a native LAP dependency.
    const associate = (candidates: Candidate[], minIoU: number) => {
      type Match = { score: number; pairs: [Track, number][] };
      let assignments = new Map<number, Match>([[0, { score: 0, pairs: [] }]]);
      for (const track of this.tracks) {
        if (used.has(track.id)) continue;
        const next = new Map(assignments);
        const dt = Math.min(time - track.time, 0.2);
        const predicted = track.box.map((x, i) => x + dt * track.velocity[i]) as Box;
        for (const [mask, match] of assignments) {
          for (const [i, candidate] of candidates.entries()) {
            const bit = 1 << i;
            if (mask & bit) continue;
            const iou = overlap(predicted, candidate.bbox);
            if (iou < minIoU) continue;
            const total = match.score + iou;
            if (total > (next.get(mask | bit)?.score ?? -1)) {
              next.set(mask | bit, { score: total, pairs: [...match.pairs, [track, i]] });
            }
          }
        }
        assignments = next;
      }
      const best = [...assignments.values()].reduce((a, b) => a.score >= b.score ? a : b);
      for (const [track, index] of best.pairs) {
        const candidate = candidates[index];
        const dt = Math.max(time - track.time, 1e-3);
        track.velocity = candidate.bbox.map((x, i) => 0.6 * track.velocity[i] + 0.4 * (x - track.box[i]) / dt) as Box;
        track.box = candidate.bbox;
        track.time = time;
        used.add(track.id);
        ids.set(candidate, track.id);
      }
    };
    associate(high, 0.25);
    associate(low, 0.45);
    for (const candidate of high) {
      if (ids.has(candidate)) continue;
      const id = this.next++;
      ids.set(candidate, id);
      this.tracks.push({ id, box: candidate.bbox, velocity: [0, 0, 0, 0], time });
    }
    return [...ids].map(([detection, id]) => ({ id, joints: detection.joints, bbox: detection.bbox }));
  }
}
