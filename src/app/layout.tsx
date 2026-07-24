import type { Metadata } from "next";
import type { ReactNode } from "react";
import "./globals.css";

export const metadata: Metadata = {
  title: "Local LLM Document Q&A (RAG)",
  description:
    "A Retrieval-Augmented Generation chatbot using Ollama, sentence-transformers, FAISS, FastAPI, and Next.js.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body className="bg-slate-950 text-slate-100 antialiased">{children}</body>
    </html>
  );
}
