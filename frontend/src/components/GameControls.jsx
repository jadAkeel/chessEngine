import React from "react";
import { CircleEqual, Cpu, ShieldAlert, Trophy, User } from "lucide-react";

// Text presentation selector: without it iOS draws the pawn as an emoji.
export const PIECE_GLYPHS = { p: "♟︎", n: "♞︎", b: "♝︎", r: "♜︎", q: "♛︎" };

export function EndIcon({ icon, className }) {
  if (icon === "draw") return <CircleEqual className={className} />;
  if (icon === "trophy") return <Trophy className={className} />;
  return <ShieldAlert className={className} />;
}

function ThinkingDots() {
  return (
    <span className="inline-flex items-center gap-0.5" aria-label="thinking">
      {[0, 150, 300].map((delay) => (
        <span key={delay} className="h-1.5 w-1.5 animate-bounce rounded-full bg-emerald-300" style={{ animationDelay: `${delay}ms` }} />
      ))}
    </span>
  );
}

export function PlayerStrip({ name, detail, color, isEngine, active, thinking, taken, advantage }) {
  const takenColor = color === "w" ? "text-zinc-500" : "text-zinc-100";
  return (
    <div
      className={`flex h-12 items-center gap-2.5 rounded-xl px-2 transition-colors ${
        active ? "bg-zinc-800/90 ring-1 ring-emerald-400/40" : "bg-zinc-900/70"
      }`}
    >
      <div
        className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-lg ${
          color === "w" ? "bg-zinc-100 text-zinc-900" : "bg-zinc-950 text-zinc-100 ring-1 ring-zinc-700"
        }`}
      >
        {isEngine ? <Cpu className="h-4 w-4" /> : <User className="h-4 w-4" />}
      </div>
      <div className="min-w-0 flex-1">
        <div className="flex items-center gap-2 text-sm leading-tight">
          <span className="truncate font-semibold text-zinc-100">{name}</span>
          {detail && <span className="shrink-0 text-xs text-zinc-500">{detail}</span>}
          {thinking && <ThinkingDots />}
        </div>
        <div className="flex h-4 items-center overflow-hidden text-[13px] leading-none">
          <span className={`truncate tracking-tighter ${takenColor}`}>{taken.map((type) => PIECE_GLYPHS[type]).join("")}</span>
          {advantage > 0 && <span className="ml-1 shrink-0 text-xs font-medium text-zinc-400">+{advantage}</span>}
        </div>
      </div>
      {active && !thinking && <span className="shrink-0 rounded-md bg-emerald-400/15 px-1.5 py-0.5 text-[11px] font-medium text-emerald-300">to move</span>}
    </div>
  );
}

export function Segmented({ options, value, onChange, disabled, label }) {
  return (
    <div role="radiogroup" aria-label={label} className="grid gap-1 rounded-xl bg-zinc-950 p-1 ring-1 ring-zinc-800" style={{ gridTemplateColumns: `repeat(${options.length}, minmax(0, 1fr))` }}>
      {options.map((option) => {
        const selected = option.value === value;
        return (
          <button
            key={option.value}
            type="button"
            role="radio"
            aria-checked={selected}
            disabled={disabled}
            onClick={() => onChange(option.value)}
            className={`h-9 rounded-lg text-sm font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${
              selected ? "bg-zinc-100 text-zinc-900" : "text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100"
            }`}
          >
            {option.label}
          </button>
        );
      })}
    </div>
  );
}

export function Panel({ title, icon, children, className = "" }) {
  return (
    <section className={`rounded-2xl border border-zinc-800/80 bg-zinc-900/80 p-4 ${className}`}>
      {title && (
        <h2 className="mb-3 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-zinc-500">
          {icon}
          {title}
        </h2>
      )}
      {children}
    </section>
  );
}

export function ActionButton({ children, className = "", ...rest }) {
  return (
    <button
      type="button"
      className={`flex h-11 items-center justify-center gap-2 rounded-xl text-sm font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-40 ${className}`}
      {...rest}
    >
      {children}
    </button>
  );
}
