export default function DemoModeBanner() {
  const appMode = process.env.NEXT_PUBLIC_APP_MODE ?? "demo";

  if (appMode !== "demo") {
    return null;
  }

  return (
    <div className="fixed bottom-4 right-4 z-50 rounded-md border border-cyan-200 bg-white px-3 py-2 text-xs font-semibold text-slate-900 shadow print:hidden">
      <span className="text-cyan-700">Fictional Demo Data</span>
      <span className="ml-2 font-normal">
        Mock execution; external search and downloads disabled.
      </span>
    </div>
  );
}
