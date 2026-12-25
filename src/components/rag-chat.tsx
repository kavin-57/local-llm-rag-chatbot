"use client";

import { FormEvent, useCallback, useEffect, useRef, useState } from "react";

type Source = {
  id: string;
  source: string;
  chunkIndex: number;
  score: number;
  snippet: string;
};

type ChatResponse = {
  answer: string;
  sources: Source[];
};

type Message = {
  role: "user" | "assistant";
  content: string;
  sources?: Source[];
};

export function RagChat() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [question, setQuestion] = useState("");
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);
  const [isUploading, setIsUploading] = useState(false);
  const [isAsking, setIsAsking] = useState(false);
  const [status, setStatus] = useState<string>("Upload one or more documents to begin.");
  const [error, setError] = useState<string | null>(null);

  const endRef = useRef<HTMLDivElement | null>(null);

  const [documents, setDocuments] = useState<string[]>([]);
  const fileRef = useRef<HTMLInputElement | null>(null);
  const apiUrl = process.env.NEXT_PUBLIC_RAG_API_URL ?? "http://127.0.0.1:8000";

  const loadDocuments = useCallback(async () => {
    try {
      const response = await fetch(`${apiUrl}/documents`);
      const body = (await response.json()) as { sources: string[] };
      setDocuments(body.sources);
    } catch {
      setError("Cannot reach the backend. Is it running?");
    }
  }, [apiUrl]);

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- state is set after the fetch
    void loadDocuments();
  }, [loadDocuments]);

  useEffect(() => {
    if (messages.length > 0) {
      endRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }, [messages, isAsking]);

  const removeDocument = async (name?: string) => {
    if (!window.confirm(name ? `Remove "${name}"?` : "Remove all documents?")) return;
    const path = name ? `/documents/${encodeURIComponent(name)}` : "/documents";
    try {
      await fetch(`${apiUrl}${path}`, { method: "DELETE" });
      setStatus(name ? `Removed ${name}.` : "Removed all documents.");
    } catch {
      setError("Could not remove. Is the backend running?");
    }
    await loadDocuments();
  };

  const uploadDocuments = async () => {
    if (selectedFiles.length === 0) {
      setError("Please choose at least one document first.");
      return;
    }

    setIsUploading(true);
    setError(null);

    try {
      const formData = new FormData();
      selectedFiles.forEach((file) => formData.append("files", file));

      const response = await fetch(`${apiUrl}/ingest`, {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        const body = (await response.json().catch(() => null)) as { detail?: string } | null;
        throw new Error(body?.detail ?? "Failed to ingest documents.");
      }

      const body = (await response.json()) as {
        ingestedDocuments: number;
        ingestedChunks: number;
      };

      setStatus(
        `Ingestion complete: ${body.ingestedDocuments} document(s), ${body.ingestedChunks} chunk(s) indexed.`
      );
      setSelectedFiles([]);
      if (fileRef.current) fileRef.current.value = "";
      await loadDocuments();
    } catch (uploadError) {
      const message = uploadError instanceof Error ? uploadError.message : "Upload failed.";
      setError(message);
    } finally {
      setIsUploading(false);
    }
  };

  const askQuestion = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!question.trim()) {
      return;
    }

    const userMessage: Message = { role: "user", content: question.trim() };
    setMessages((prev) => [...prev, userMessage]);
    setQuestion("");
    setError(null);
    setIsAsking(true);

    try {
      const response = await fetch(`${apiUrl}/chat`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ message: userMessage.content, topK: 4 }),
      });

      if (!response.ok) {
        const body = (await response.json().catch(() => null)) as { detail?: string } | null;
        throw new Error(body?.detail ?? "Failed to get chat response.");
      }

      const body = (await response.json()) as ChatResponse;
      const assistantMessage: Message = {
        role: "assistant",
        content: body.answer,
        sources: body.sources,
      };

      setMessages((prev) => [...prev, assistantMessage]);
    } catch (chatError) {
      const message = chatError instanceof Error ? chatError.message : "Chat failed.";
      setError(message);
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: "I couldn't complete that request. Please check backend/Ollama availability and try again.",
        },
      ]);
    } finally {
      setIsAsking(false);
    }
  };

  return (
    <main className="min-h-screen bg-slate-950 text-slate-100">
      <div className="mx-auto flex w-full max-w-6xl flex-col gap-6 px-4 py-8 md:px-8">
        <header className="rounded-2xl border border-slate-800 bg-slate-900/70 p-6 backdrop-blur">
          <p className="text-xs uppercase tracking-[0.18em] text-indigo-300">Local RAG</p>
          <h1 className="mt-2 text-2xl font-semibold md:text-3xl">Local LLM Document Q&A Chatbot</h1>
          <p className="mt-3 max-w-3xl text-sm text-slate-300 md:text-base">
            Upload your documents, then ask questions. Answers are grounded by retrieved chunks from a local
            FAISS index and include source citations.
          </p>
        </header>

        <section className="grid gap-6 lg:grid-cols-[360px_1fr]">
          <aside className="rounded-2xl border border-slate-800 bg-slate-900 p-5">
            <h2 className="text-lg font-semibold">1) Document Ingestion</h2>
            <p className="mt-1 text-sm text-slate-300">Supported: TXT, MD, CSV, JSON, PDF</p>

            <label className="mt-4 block text-sm font-medium text-slate-200" htmlFor="file-upload">
              Choose files
            </label>
            <input
              id="file-upload"
              ref={fileRef}
              accept=".txt,.md,.markdown,.csv,.json,.pdf"
              type="file"
              multiple
              className="mt-2 block w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-200 file:mr-3 file:rounded-md file:border-0 file:bg-indigo-600 file:px-3 file:py-1.5 file:text-sm file:font-medium file:text-white hover:file:bg-indigo-500"
              onChange={(event) => setSelectedFiles(Array.from(event.target.files ?? []))}
            />

            <ul className="mt-3 space-y-1 text-xs text-slate-400">
              {selectedFiles.length === 0 ? (
                <li>No files selected.</li>
              ) : (
                selectedFiles.map((file) => <li key={file.name}>• {file.name}</li>)
              )}
            </ul>

            <button
              type="button"
              onClick={uploadDocuments}
              disabled={isUploading}
              className="mt-4 w-full rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white transition hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {isUploading ? "Indexing..." : "Ingest Documents"}
            </button>

            <div className="mt-4 rounded-lg border border-slate-700 bg-slate-950 p-3 text-xs text-slate-300">{status}</div>
            {error && <p className="mt-3 text-xs text-rose-300">{error}</p>}

            <h3 className="mt-5 text-sm font-semibold">Indexed documents ({documents.length})</h3>
            <ul className="mt-2 space-y-1 text-xs text-slate-300">
              {documents.map((name) => (
                <li key={name} className="flex items-center justify-between gap-2">
                  <span className="truncate">{name}</span>
                  <button type="button" onClick={() => removeDocument(name)} className="text-rose-300 hover:text-rose-200">
                    Remove
                  </button>
                </li>
              ))}
            </ul>
            {documents.length > 1 && (
              <button type="button" onClick={() => removeDocument()} className="mt-2 text-xs text-rose-300 underline">
                Remove all
              </button>
            )}
          </aside>

          <section className="flex min-h-[60vh] flex-col rounded-2xl border border-slate-800 bg-slate-900">
            <div className="border-b border-slate-800 px-5 py-4">
              <h2 className="text-lg font-semibold">2) Ask Questions</h2>
              <p className="text-sm text-slate-300">Backend: {apiUrl}</p>
            </div>

            <div className="flex-1 space-y-4 overflow-y-auto px-5 py-4">
              {messages.length === 0 ? (
                <p className="text-sm text-slate-400">
                  Example: “What are the key policies in this document? Please cite the sources.”
                </p>
              ) : (
                messages.map((message, index) => (
                  <article
                    key={`${message.role}-${index}`}
                    className={`max-w-[92%] rounded-xl p-4 text-sm ${
                      message.role === "user"
                        ? "ml-auto bg-indigo-600 text-white"
                        : "border border-slate-700 bg-slate-950 text-slate-100"
                    }`}
                  >
                    <p className="whitespace-pre-wrap leading-relaxed">{message.content}</p>

                    {message.role === "assistant" && message.sources && message.sources.length > 0 && (
                      <div className="mt-4 space-y-2 rounded-lg border border-slate-800 bg-slate-900 p-3">
                        <p className="text-xs font-semibold uppercase tracking-wide text-indigo-300">Sources</p>
                        {message.sources.map((source) => (
                          <div key={source.id} className="rounded-md border border-slate-700 bg-slate-950 p-2">
                            <p className="text-xs text-slate-200">
                              <span className="font-semibold">{source.id}</span> • {source.source} • chunk {source.chunkIndex}
                              {" • "}
                              score {(source.score * 100).toFixed(1)}%
                            </p>
                            <p className="mt-1 text-xs text-slate-400">{source.snippet}</p>
                          </div>
                        ))}
                      </div>
                    )}
                  </article>
                ))
              )}
              {isAsking && <p className="text-sm text-slate-400">Thinking with retrieved context...</p>}
              <div ref={endRef} />
            </div>

            <form onSubmit={askQuestion} className="border-t border-slate-800 p-4">
              <div className="flex flex-col gap-3 md:flex-row">
                <input
                  value={question}
                  onChange={(event) => setQuestion(event.target.value)}
                  placeholder="Ask a question about your uploaded documents..."
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-4 py-2.5 text-sm text-slate-100 outline-none ring-indigo-500 placeholder:text-slate-500 focus:ring-2"
                />
                <button
                  type="submit"
                  disabled={isAsking}
                  className="rounded-lg bg-emerald-600 px-5 py-2.5 text-sm font-medium text-white transition hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-60"
                >
                  {isAsking ? "Asking..." : "Send"}
                </button>
              </div>
            </form>
          </section>
        </section>
      </div>
    </main>
  );
}
