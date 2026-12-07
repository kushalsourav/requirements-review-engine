// One shared LISTEN connection for the whole API; SSE streams subscribe by review id.
// The worker sends NOTIFY agui_events '{"review_id": "...", "id": 123}' after storing each AG-UI event.
import { sql } from "../db/client";

type Listener = (eventId: number) => void;
const subscribers = new Map<string, Set<Listener>>();
let listening: Promise<unknown> | null = null;

export function ensureListening() {
  listening ??= sql.listen("agui_events", (payload) => {
    try {
      const { review_id, id } = JSON.parse(payload);
      subscribers.get(review_id)?.forEach((fn) => fn(Number(id)));
    } catch {
      /* ignore malformed payloads */
    }
  });
  return listening;
}

export function subscribe(reviewId: string, fn: Listener): () => void {
  let set = subscribers.get(reviewId);
  if (!set) subscribers.set(reviewId, (set = new Set()));
  set.add(fn);
  return () => {
    // A closed stream may clean up after its replacement subscribed to this review.
    if (set!.delete(fn) && !set!.size && subscribers.get(reviewId) === set) subscribers.delete(reviewId);
  };
}
