import { describe, expect, it } from "vitest";
import { createSseParser } from "./sse";

describe("createSseParser", () => {
  it("handles events split arbitrarily across chunk boundaries", () => {
    const parser = createSseParser();

    expect(parser.push('event: token\nda')).toEqual([]);
    expect(parser.push('ta: {"text": "Hello')).toEqual([]);
    expect(parser.push(' world"}\r')).toEqual([]);

    const out = parser.push('\n\r\nevent: done\ndata: {"thread_id":"t1","answer":"Hello world"}\n\n');
    expect(out).toEqual([
      { event: "token", data: { text: "Hello world" } },
      { event: "done", data: { thread_id: "t1", answer: "Hello world" } },
    ]);
    expect(parser.flush()).toEqual([]);
  });

  it("handles multiple events inside a single chunk and multi-line data", () => {
    const parser = createSseParser();

    const chunk = [
      'event: tool_call',
      'data: {"id":"tc1","name":"get_usage",',
      'data: "args":{"start":"2026-12-01","end":"2026-12-05"}}',
      '',
      'event: tool_result',
      'data: {"tool_call_id":"tc1","name":"get_usage","summary":"5 buckets"}',
      '',
      'event: token',
      'data: {"text":"Hi"}',
      '',
      '',
    ].join("\n");

    const events = parser.push(chunk);
    expect(events).toEqual([
      {
        event: "tool_call",
        data: { id: "tc1", name: "get_usage", args: { start: "2026-12-01", end: "2026-12-05" } },
      },
      {
        event: "tool_result",
        data: { tool_call_id: "tc1", name: "get_usage", summary: "5 buckets" },
      },
      {
        event: "token",
        data: { text: "Hi" },
      },
    ]);
  });

  it("holds a partial trailing event until completed or flushed", () => {
    const parser = createSseParser();

    const first = parser.push('event: token\ndata: {"text":"part1"}\n\nevent: done\ndata: {"thread_id":"t2"');
    expect(first).toEqual([{ event: "token", data: { text: "part1" } }]);
    expect(parser.getPending()).toBe('event: done\ndata: {"thread_id":"t2"');

    // Completing the trailing chunk emits the second event.
    expect(parser.push(',"answer":"part1"}\n\n')).toEqual([
      { event: "done", data: { thread_id: "t2", answer: "part1" } },
    ]);

    // A truncated partial event left on stream EOF produces a safe error instead of crashing.
    parser.push('event: token\ndata: {"truncated');
    const flushed = parser.flush();
    expect(flushed).toHaveLength(1);
    expect(flushed[0].event).toBe("error");
  });

  it("parses typed error events cleanly", () => {
    const parser = createSseParser();
    const events = parser.push(
      'event: error\ndata: {"message":"429 RESOURCE_EXHAUSTED","type":"ResourceExhausted","thread_id":"t-err"}\n\n',
    );
    expect(events).toEqual([
      {
        event: "error",
        data: {
          message: "429 RESOURCE_EXHAUSTED",
          type: "ResourceExhausted",
          thread_id: "t-err",
        },
      },
    ]);
  });

  it("handles \\r\\n line endings and \\r\\n\\r\\n event separators", () => {
    const parser = createSseParser();
    const part1 =
      'event: tool_call\r\n' +
      'data: {"id":"tc_crlf","name":"get_goals","args":{}}\r\n\r\n' +
      'event: token\r\n' +
      'data: {"text":\r\n' +
      'data: "Line1"}\r\n\r';
    const first = parser.push(part1);
    expect(first).toEqual([
      {
        event: "tool_call",
        data: { id: "tc_crlf", name: "get_goals", args: {} },
      },
    ]);

    const part2 =
      '\n' +
      'event: done\r\n' +
      'data: {"thread_id":"t-crlf","answer":"Line1"}\r\n\r\n';
    const second = parser.push(part2);
    expect(second).toEqual([
      { event: "token", data: { text: "Line1" } },
      { event: "done", data: { thread_id: "t-crlf", answer: "Line1" } },
    ]);
    expect(parser.flush()).toEqual([]);
  });
});
