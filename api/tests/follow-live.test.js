import { test, expect } from "bun:test";
import "../public/follow-live.js";

test("reading an old step freezes scrolling and counts new steps until End", () => {
  let resized;
  globalThis.ResizeObserver = class {
    constructor(callback) { resized = callback; }
    observe() {}
  };
  globalThis.matchMedia = () => ({ matches: true });
  class Node extends EventTarget {
    style = {};
    clientHeight = 100;
    scrollHeight = 500;
    scrollTop = 0;
    setAttribute() {}
  }
  const scroller = new Node(), chip = new Node(), jump = new Node();
  const follow = useFollowLive({ scroller, content: new Node(), chip, jump });
  resized();
  scroller.dispatchEvent(Object.assign(new Event("wheel"), { deltaY: -20 }));
  scroller.scrollTop = 220;
  scroller.scrollHeight = 600;
  for (let i = 0; i < 3; i++) follow.step();
  resized();
  expect(scroller.scrollTop).toBe(220);
  expect(scroller.style.overflowAnchor).toBe("auto");
  expect(jump.textContent).toContain("3 new steps");
  scroller.dispatchEvent(Object.assign(new Event("keydown", { cancelable: true }), { key: "End" }));
  expect(follow.following).toBe(true);
  expect(jump.hidden).toBe(true);
  expect(scroller.scrollTop).toBe(600);
});
