import "./globals.css";
import type { Metadata } from "next";
import Link from "next/link";

export const metadata: Metadata = {
  title: "FactoryVision AI",
  description: "Industrial visual anomaly detection dashboard",
};

const links = [
  ["/", "Live Inspection"],
  ["/history", "History"],
  ["/performance", "Model Performance"],
  ["/categories", "Category Analysis"],
  ["/report", "Multimodal Report"],
  ["/architecture", "Architecture"],
];

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <div className="factory-root">
          <aside className="sidebar">
            <div className="brand">
              FactoryVision AI
              <span>Visual anomaly detection</span>
            </div>
            <nav>
              {links.map(([href, label]) => (
                <Link key={href} href={href}>
                  {label}
                </Link>
              ))}
            </nav>
          </aside>
          <main className="main">{children}</main>
        </div>
      </body>
    </html>
  );
}
