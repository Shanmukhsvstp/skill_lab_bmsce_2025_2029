"use client";

import { useState } from "react";

export default function Home() {
  const [comment, setComment] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handlePredict = async () => {
    if (!comment.trim()) return;
    setLoading(true);
    setError("");
    setResult(null);

    try {
      const res = await fetch("http://localhost:8000/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ comment }),
      });

      if (!res.ok) {
        throw new Error(`API error: ${res.status}`);
      }

      const data = await res.json();
      setResult(data);
    } catch (err) {
      setError(err.message || "Could not connect to the API. Make sure api.py is running.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="flex flex-col flex-1 items-center justify-center min-h-screen bg-zinc-50 dark:bg-black px-4">
      <main className="w-full max-w-xl bg-white dark:bg-zinc-900 rounded-2xl shadow-lg p-8 flex flex-col gap-6">
        <div className="text-center">
          <h1 className="text-3xl font-bold text-zinc-900 dark:text-white">
            Spam Comment Classifier
          </h1>
          <p className="text-zinc-500 dark:text-zinc-400 mt-2">
            Powered by DistilBERT — paste a comment below to check if it&apos;s spam.
          </p>
        </div>

        <div className="flex flex-col gap-3">
          <textarea
            className="w-full h-32 p-4 rounded-xl border border-zinc-300 dark:border-zinc-700 bg-zinc-50 dark:bg-zinc-800 text-zinc-900 dark:text-white resize-none focus:outline-none focus:ring-2 focus:ring-blue-500"
            placeholder="Type or paste a comment here..."
            value={comment}
            onChange={(e) => setComment(e.target.value)}
          />
          <button
            onClick={handlePredict}
            disabled={loading || !comment.trim()}
            className="w-full py-3 rounded-xl font-semibold text-white bg-blue-600 hover:bg-blue-700 disabled:opacity-50 disabled:cursor-not-allowed transition-colors cursor-pointer"
          >
            {loading ? "Checking..." : "Check Comment"}
          </button>
        </div>

        {error && (
          <div className="p-4 rounded-xl bg-red-50 dark:bg-red-950 border border-red-200 dark:border-red-800 text-red-700 dark:text-red-300 text-sm">
            {error}
          </div>
        )}

        {result && (
          <div
            className={`p-6 rounded-xl border ${
              result.is_spam
                ? "bg-red-50 dark:bg-red-950 border-red-200 dark:border-red-800"
                : "bg-green-50 dark:bg-green-950 border-green-200 dark:border-green-800"
            }`}
          >
            <div className="flex items-center gap-3 mb-3">
              <span
                className={`text-2xl font-bold ${
                  result.is_spam
                    ? "text-red-600 dark:text-red-400"
                    : "text-green-600 dark:text-green-400"
                }`}
              >
                {result.is_spam ? "🚫 SPAM" : "✅ NOT SPAM"}
              </span>
              <span className="text-zinc-500 dark:text-zinc-400 text-sm">
                ({(result.confidence * 100).toFixed(1)}% confidence)
              </span>
            </div>
            <div className="text-sm text-zinc-600 dark:text-zinc-300 space-y-1">
              <p>Spam probability: {(result.spam_probability * 100).toFixed(2)}%</p>
              <p>Ham probability: {(result.ham_probability * 100).toFixed(2)}%</p>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}