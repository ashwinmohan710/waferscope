import { useEffect, useRef } from "react";

type Props = { rows: number; cols: number; dies: string; heat?: number[]; size: number; glow?: boolean };

/** Draw each die as a tile on a round wafer. With heat, dim the dies the model paid less attention to. */
export default function WaferMap({ rows, cols, dies, heat, size, glow }: Props) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current!;
    const scale = window.devicePixelRatio || 1;
    canvas.width = canvas.height = size * scale;
    const g = canvas.getContext("2d")!;
    g.scale(scale, scale);
    g.clearRect(0, 0, size, size);
    const inner = size * 0.9;
    const cw = inner / cols;
    const ch = inner / rows;
    const offset = size * 0.05;
    g.beginPath();
    g.ellipse(size / 2, size / 2, size * 0.485, size * 0.485, 0, 0, Math.PI * 2);
    g.fillStyle = "#0b1a22";
    g.fill();
    g.strokeStyle = "#2b5564";
    g.lineWidth = Math.max(1, size / 300);
    g.stroke();
    const gap = size > 200 ? 1 : 0.2;
    for (let pass = 1; pass <= 2; pass++) {
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const i = r * cols + c;
          if (dies[i] !== String(pass)) continue;
          const weight = heat ? 0.2 + 0.8 * heat[i] : 1;
          if (pass === 2) {
            g.shadowColor = "#ff7a2f";
            g.shadowBlur = glow ? size / 40 : 0;
            g.fillStyle = `rgba(255, ${Math.round(122 + (heat ? 90 * heat[i] : 0))}, 47, ${Math.max(weight, 0.35)})`;
          } else {
            g.fillStyle = heat ? `rgba(70, 205, 196, ${0.08 + 0.75 * heat[i]})` : "#1d6470";
          }
          g.fillRect(offset + c * cw, offset + r * ch, Math.max(cw - gap, 0.6), Math.max(ch - gap, 0.6));
        }
      }
    }
    g.shadowBlur = 0;
  }, [rows, cols, dies, heat, size, glow]);
  return <canvas ref={ref} style={{ width: size, height: size, maxWidth: "100%" }} aria-label="Wafer map" />;
}
