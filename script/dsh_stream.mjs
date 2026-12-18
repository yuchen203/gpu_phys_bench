// A dsh (DeepSeek Harness) plugin that streams the session's event log to
// stdout as JSONL, one object per line.
//
// The other harnesses this benchmark drives already emit a JSON event stream on
// stdout (claude's --output-format stream-json, codex's --json, opencode's
// --format json); dsh's headless profile prints only the final assistant text
// and keeps its transcript in a zstd-compressed session log under $DSH_HOME.
// That log is written by the agent's own uid, so it is both unreadable to the
// harness after the sandbox tears the agent's home down and, in principle,
// rewritable by the agent it records. Streaming through the pipe the harness
// already owns avoids both: what reaches log/<test>/agent.log came out of the
// process, not off a disk the agent can reach.
//
// script/sandbox.sh copies this file into the agent's profile directory and
// script/dsh_patch.yml inserts it, so it is loaded by relative path and needs
// no package of its own.
//
// assistant/chunk events are dropped: they are the token-level deltas of the
// assembled assistant/message that follows, and keeping them multiplies the log
// size for nothing a reader or an audit uses.

export const name = 'gsb-stream'

export function apply(ctx) {
  ctx.on('session/event', (session, event) => {
    if (event.type === 'assistant/chunk') return
    let line
    try {
      line = JSON.stringify(event)
    } catch {
      return  // an event that will not serialize is not worth failing a run over
    }
    process.stdout.write(line + '\n')
  })
}
