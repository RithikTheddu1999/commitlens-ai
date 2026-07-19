import type { Metadata } from "next";
import "./globals.css";
import { TooltipProvider } from "@/components/ui/tooltip"
import DemoModeBanner from "./components/shared/demo-mode-banner";

export const metadata: Metadata = {
  title: "CommitLens AI",
  description: "Evidence-backed executive commitment monitoring.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>
        <TooltipProvider>
          <DemoModeBanner />
          {children}
        </TooltipProvider>
      </body>
    </html >
  );
}
