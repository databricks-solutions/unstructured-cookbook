import { NavLink } from "react-router-dom";

// Left catalog: the same guide-style list as the original app, grouped by file type.
const GROUPS: { title: string; items: { to: string; num: string; label: string }[] }[] = [
  { title: "Documents", items: [
    { to: "/recipes/w2", num: "01", label: "PDF · W-2 forms" },
    { to: "/recipes/research", num: "02", label: "PDF · Research papers" },
    { to: "/recipes/pptx", num: "03", label: "PowerPoint" },
  ] },
  { title: "Audio", items: [
    { to: "/recipes/speech", num: "04", label: "Speech" },
    { to: "/recipes/sound", num: "05", label: "Sound effects" },
  ] },
  { title: "Video", items: [{ to: "/recipes/video", num: "06", label: "Video (MP4)" }] },
  { title: "API", items: [{ to: "/realtime", num: "07", label: "Real-time API" }] },
];

export default function Sidebar() {
  return (
    <aside className="sidebar">
      <NavLink to="/" end className="side-link">Overview</NavLink>
      {GROUPS.map((g) => (
        <div key={g.title} className="side-group">
          <div className="side-title">{g.title}</div>
          {g.items.map((i) => (
            <NavLink key={i.to} to={i.to} className="side-link">
              <span className="side-num">{i.num}</span>{i.label}
            </NavLink>
          ))}
        </div>
      ))}
    </aside>
  );
}
