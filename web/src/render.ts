import type { Frame, Point, Schema, Tier } from "./protocol";

export type Colors = Record<"bg" | "fg" | "muted" | "border" | "accent" | "green" | "yellow" | "orange" | "red" | "violet" | "aqua", string>;
export const tierColor: Record<Tier, keyof Colors> = {
  NORMAL: "green", WATCH: "yellow", IMMINENT: "orange", CONFIRMED: "red",
};

function visible(point: Point): point is [number, number] {
  return point[0] !== null && point[1] !== null;
}

export function paint(canvas: HTMLCanvasElement, frame: Frame, schema: Schema, colors: Colors, image?: CanvasImageSource) {
  if (canvas.width !== frame.width || canvas.height !== frame.height) {
    canvas.width = frame.width;
    canvas.height = frame.height;
  }
  const ctx = canvas.getContext("2d")!;
  const scale = frame.width / 960;
  ctx.fillStyle = colors.bg;
  ctx.fillRect(0, 0, frame.width, frame.height);
  if (image) ctx.drawImage(image, 0, 0, frame.width, frame.height);
  if (!image) {
    ctx.globalAlpha = 0.28;
    for (let x = 0; x < frame.width; x += 32) line([x, 0], [x, frame.height], colors.border, 1);
    for (let y = 0; y < frame.height; y += 32) line([0, y], [frame.width, y], colors.border, 1);
    ctx.globalAlpha = 1;
  }
  function line(a: Point, b: Point, color: string, width: number) {
    if (!visible(a) || !visible(b)) return;
    ctx.strokeStyle = color;
    ctx.lineWidth = width * scale;
    ctx.beginPath();
    ctx.moveTo(...a);
    ctx.lineTo(...b);
    ctx.stroke();
  }
  function tag(value: string, x: number, y: number, color: string) {
    ctx.font = `600 ${15 * scale}px monospace`;
    ctx.fillStyle = colors.bg;
    ctx.fillRect(x - 4 * scale, y - 15 * scale, ctx.measureText(value).width + 8 * scale, 20 * scale);
    ctx.fillStyle = color;
    ctx.fillText(value, x, y);
  }
  const people = new Map(frame.people.map((person) => [person.id, person]));
  for (const pair of frame.pairs) {
    const a = people.get(pair.ids[0])!.hip;
    const b = people.get(pair.ids[1])!.hip;
    const selected = frame.focus?.every((id, i) => pair.ids[i] === id);
    const color = pair.strike ? colors.red : selected ? colors.accent : colors.border;
    line(a, b, color, selected ? 3 : 1);
    if (selected && visible(a) && visible(b) && pair.features[0] !== null) {
      tag(`${pair.features[0].toFixed(2)} TL`, (a[0] + b[0]) / 2 - 25 * scale, (a[1] + b[1]) / 2 + 25 * scale, color);
    }
  }
  const palette = [colors.aqua, colors.accent, colors.violet, colors.orange, colors.green, colors.fg];
  for (const person of frame.people) {
    const color = palette[person.id % palette.length];
    for (const [a, b] of schema.edges) line(person.joints[a], person.joints[b], color, 3);
    for (const [i, index] of schema.wrists.entries()) {
      const point = person.joints[index];
      if (!visible(point)) continue;
      const velocity = person.wrist_speed[i] ?? 0;
      ctx.beginPath();
      ctx.arc(...point, Math.min(4 + velocity * 1.5, 18) * scale, 0, 2 * Math.PI);
      ctx.fillStyle = velocity >= 4 ? colors.red : color;
      ctx.fill();
    }
    if (visible(person.head)) tag(`#${person.id}`, person.head[0] - 10 * scale, person.head[1] - 13 * scale, color);
  }
  for (const pair of frame.pairs) {
    const strike = pair.strike;
    if (!strike) continue;
    const a = people.get(strike.attacker)!.joints[strike.limb];
    const b = people.get(strike.target)!.head;
    if (!visible(a) || !visible(b)) continue;
    line(a, b, colors.red, 2.5);
    const angle = Math.atan2(b[1] - a[1], b[0] - a[0]);
    for (const direction of [-1, 1]) {
      const side = angle + direction * 0.55;
      line([b[0] - 13 * scale * Math.cos(side), b[1] - 13 * scale * Math.sin(side)], b, colors.red, 2.5);
    }
  }
}
