import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "DataForge AI",
  description: "End-to-end agentic ML data preparation pipeline",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <header style={{
          background: "white",
          borderBottom: "1px solid #eee",
          padding: "1rem 2rem",
          display: "flex",
          alignItems: "center",
          gap: "12px",
          position: "sticky",
          top: 0,
          zIndex: 100,
          boxShadow: "0 1px 8px rgba(83,64,184,0.07)"
        }}>
          <div style={{
            width: 36, height: 36,
            background: "var(--brand)",
            borderRadius: 8,
            display: "flex", alignItems: "center", justifyContent: "center",
            color: "white", fontWeight: 700, fontSize: 16
          }}>D</div>
          <div>
            <div style={{ fontWeight: 600, fontSize: 16, color: "var(--brand)" }}>DataForge AI</div>
            <div style={{ fontSize: 11, color: "#888" }}>Agentic ML Data Preparation</div>
          </div>
        </header>
        <main style={{ minHeight: "calc(100vh - 60px)", padding: "2rem" }}>
          {children}
        </main>
      </body>
    </html>
  );
}