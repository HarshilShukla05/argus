export type Tier = "NORMAL" | "WATCH" | "IMMINENT" | "CONFIRMED";
export type Point = [number | null, number | null];
export type Forecast = {
  attacker: number; target: number; limb: number; time_to_contact: number;
  miss_distance: number; speed: number;
};
export type Pair = {
  ids: [number, number]; features: (number | null)[]; strike: Forecast | null; strikes: Forecast[];
  evidence: { score: number; logit: number; reasons: string[] };
};
export type Frame = {
  frame: number; t: number; width: number; height: number;
  people: { id: number; joints: Point[]; hip: Point; head: Point; wrist_speed: number[] }[];
  thresholds: [number, number];
  pairs: Pair[]; focus: [number, number] | null; reasons: string[];
  scene: { tier: Tier; pattern: string; score: number; n_active_dyads: number; max_in_degree: number };
};
export type Schema = { edges: [number, number][]; wrists: number[]; features: string[] };
export type Manifest = { files: Record<string, { bytes: number; brotli: number }> };
export type Scenario = "one_on_one" | "mob" | "hug" | "crowd";
export type Detection = { id: number; joints: [number, number, number][]; bbox: [number, number, number, number] };
