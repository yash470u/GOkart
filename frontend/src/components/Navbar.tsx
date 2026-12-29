"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { Activity, BarChart3, Boxes, Cpu, Layers, ScanLine, ShoppingCart } from "lucide-react";
import { apiFetch, OverviewResponse } from "@/lib/api";

const NAV_ITEMS = [
  { href: "/", label: "Overview", icon: ShoppingCart },
  { href: "/recognize", label: "Live Scanner", icon: ScanLine },
  { href: "/studio", label: "Training Studio", icon: Layers },
  { href: "/experiments", label: "Analytics", icon: BarChart3 },
  { href: "/catalog", label: "Catalog & Rollback", icon: Boxes },
];

export function Navbar() {
  const pathname = usePathname();
  const [overview, setOverview] = useState<OverviewResponse | null>(null);

  useEffect(() => {
    apiFetch<OverviewResponse>("/analytics/overview")
      .then(setOverview)
      .catch(() => {});
  }, [pathname]);

  return (
    <header className="sticky top-0 z-40 border-b border-slate-800/80 bg-[#0b101b]/90 backdrop-blur">
      <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3 sm:px-6 lg:px-8">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-emerald-500/15 text-emerald-400 ring-1 ring-emerald-500/30">
            <ShoppingCart className="h-5 w-5" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="text-base font-bold tracking-tight text-white">GOkart</span>
              <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-emerald-300">
                EWC CIL
              </span>
            </div>
            <p className="text-[11px] text-slate-400">Incremental Grocery SKU Recognition</p>
          </div>
        </div>

        <nav className="hidden items-center gap-1 lg:flex">
          {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
            const active = pathname === href;
            return (
              <Link
                key={href}
                href={href}
                className={`flex items-center gap-1.5 whitespace-nowrap rounded-lg px-3 py-2 text-sm font-medium transition ${
                  active
                    ? "bg-emerald-500/15 text-emerald-300 ring-1 ring-emerald-500/30"
                    : "text-slate-300 hover:bg-slate-800/70 hover:text-white"
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" />
                {label}
              </Link>
            );
          })}
        </nav>

        <div className="flex items-center gap-2 text-xs shrink-0">
          {overview ? (
            <>
              <span
                title={overview.hardware.gpu_name}
                className="hidden items-center gap-1.5 whitespace-nowrap rounded-full border border-slate-700 bg-slate-900/90 px-2.5 py-1 text-slate-300 sm:inline-flex"
              >
                <Cpu className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
                {overview.hardware.cuda_available
                  ? overview.hardware.gpu_name.replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "")
                  : "CPU"}
              </span>
              {overview.active_checkpoint && (
                <span className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 text-emerald-300">
                  <Activity className="h-3.5 w-3.5 shrink-0" />
                  Stage {overview.active_checkpoint.stage_idx} ({overview.active_checkpoint.num_classes} SKUs)
                </span>
              )}
            </>
          ) : (
            <span className="rounded-full border border-slate-700 px-2.5 py-1 text-slate-400">
              API Standby
            </span>
          )}
        </div>
      </div>

      {/* Mobile Nav */}
      <div className="flex gap-1 overflow-x-auto border-t border-slate-800/60 px-4 py-2 lg:hidden">
        {NAV_ITEMS.map(({ href, label }) => {
          const active = pathname === href;
          return (
            <Link
              key={href}
              href={href}
              className={`whitespace-nowrap rounded-md px-2.5 py-1 text-xs font-medium ${
                active ? "bg-emerald-500/20 text-emerald-300" : "text-slate-400"
              }`}
            >
              {label}
            </Link>
          );
        })}
      </div>
    </header>
  );
}
