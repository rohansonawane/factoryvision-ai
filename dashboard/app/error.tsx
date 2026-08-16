"use client";

export default function ErrorState({ error }: { error: Error & { digest?: string } }) {
  return (
    <div className="error card">
      Dashboard error: {error.message}. Check that the API is running on port 8103.
    </div>
  );
}
