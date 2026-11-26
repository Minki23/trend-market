import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "TrendMarket — AI Stock Prediction & Multi-Model Comparison",
  description:
    "2-Day Ahead Stock Prediction (t+1 & t+2), Configurable Return Categories (1..5), and 29 Regression & Classification Methods via MQTT",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
