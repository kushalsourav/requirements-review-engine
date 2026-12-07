/** Follow a growing DOM timeline. Use the same controller for any scrolling panel. */
globalThis.useFollowLive = function useFollowLive({ scroller, content, chip, jump, threshold = 40, onResume = () => {} }) {
  let following = true;
  let unseen = 0;
  let lastTop = 0;
  let touchY;
  let smoothUntil = 0;
  const nearBottom = () => scroller.scrollHeight - scroller.clientHeight - scroller.scrollTop <= threshold;

  function paint() {
    scroller.style.overflowAnchor = following ? "none" : "auto";
    chip.textContent = following ? "● Following live" : "⏸ Paused";
    chip.setAttribute("aria-pressed", String(following));
    jump.hidden = following;
    jump.textContent = unseen ? `↓ ${unseen} new ${unseen === 1 ? "step" : "steps"} · Jump to live` : "↓ Jump to live";
  }
  function pause() {
    if (!following) return;
    following = false;
    smoothUntil = 0;
    lastTop = scroller.scrollTop;
    paint();
  }
  function bottom(animate = false) {
    if (!following || !scroller.clientHeight || performance.now() < smoothUntil) return;
    if (animate && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
      smoothUntil = performance.now() + 1250;
      scroller.scrollTo({ top: scroller.scrollHeight, behavior: "smooth" });
    } else {
      scroller.scrollTop = scroller.scrollHeight;
      lastTop = scroller.scrollTop;
    }
  }
  function resume(animate = false) {
    following = true;
    unseen = 0;
    smoothUntil = 0;
    paint();
    onResume();
    bottom(animate);
  }

  const observer = new ResizeObserver(() => bottom());
  observer.observe(content);
  observer.observe(scroller);
  scroller.addEventListener("scroll", () => {
    const top = scroller.scrollTop;
    if (top < lastTop && !nearBottom()) pause();
    else if (!following && top > lastTop && nearBottom()) resume();
    lastTop = scroller.scrollTop;
  }, { passive: true });
  scroller.addEventListener("wheel", (e) => { if (e.deltaY < 0) pause(); }, { passive: true });
  scroller.addEventListener("touchstart", (e) => { touchY = e.touches[0]?.clientY; }, { passive: true });
  scroller.addEventListener("touchmove", (e) => {
    const y = e.touches[0]?.clientY;
    if (y !== undefined && touchY !== undefined && y > touchY + 2) pause();
    touchY = y;
  }, { passive: true });
  scroller.addEventListener("pointerdown", (e) => {
    if (e.target.closest?.(".step, .ev")) pause();
    if (e.target === scroller && scroller.scrollHeight > scroller.clientHeight) pause();
  });
  scroller.addEventListener("keydown", (e) => {
    if (e.target.matches?.("input, textarea, select, [contenteditable=true]")) return;
    if (["ArrowUp", "PageUp", "Home"].includes(e.key)) pause();
    if (e.key === "End") { e.preventDefault(); resume(true); }
  });
  chip.addEventListener("click", () => following ? pause() : resume(true));
  jump.addEventListener("click", () => resume(true));
  paint();
  return {
    pause, resume, reset: () => resume(),
    step() { if (!following) { unseen += 1; paint(); } },
    get following() { return following; },
  };
};
