import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "ODEE PDF → Questions → Excel",
  description: "Upload PDFs, extract schema-validated questions, download as Excel.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="h-full antialiased">
      <body className="min-h-full flex flex-col">{children}</body>
    </html>
  );
}
