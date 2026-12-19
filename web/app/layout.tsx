import type { Metadata } from "next";
import type { ReactNode } from "react";
import "./styles.css";

export const metadata: Metadata = {
  title: "長調・短調の聞き分け | NeuralWorld",
  description: "同じ旋律の長調版と短調版を聴き比べ、未学習の曲での判定を確かめる実験。",
};

export default function Layout({ children }: Readonly<{ children: ReactNode }>) {
  return <html lang="ja"><body>{children}</body></html>;
}
