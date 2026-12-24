/**
 * Google Apps Script: receives finished listening-test sessions (POST from listen_page.html) and appends
 * one row per session to the sheet "answers" of the spreadsheet this script is bound to.
 * Setup: notes/listening_setup.md. Deploy as a web app: Execute as = Me, Who has access = Anyone.
 * Analysis: File > Download > CSV of the "answers" sheet, then scripts/listen_analysis.py ... answers.csv
 *
 * The endpoint is public, so it stores nothing it did not receive (no IP, no account), caps the size,
 * keeps every cell plain text (no formulas), and answers {"ok": true, "id": <submission_id>} only after
 * the row is written; the page shows "sent" only on that exact answer. A GET (also what a POST becomes
 * after an unexpected redirect) never answers ok.
 */
const SHEET_NAME = "answers";
const MAX_CHARS = 45000;  // one Sheets cell holds at most 50 000 characters
const HEADER = ["received_at", "submission_id", "code", "version", "stage", "block", "device", "background",
                "n_responses", "started", "finished", "json"];

function doPost(e) {
  const lock = LockService.getScriptLock();
  let locked = false;
  try {
    const body = (e && e.postData && e.postData.contents) || "";
    if (body.length > MAX_CHARS) return reply_({ ok: false, error: "too_large" });
    const s = JSON.parse(body);
    if (!s || typeof s !== "object" || !Array.isArray(s.responses) || typeof s.version !== "string"
        || typeof s.submission_id !== "string" || !/^[0-9a-f]{1,64}$/.test(s.submission_id)) {
      return reply_({ ok: false, error: "bad_payload" });
    }
    lock.waitLock(20000);
    locked = true;
    const ss = SpreadsheetApp.getActiveSpreadsheet();
    let sh = ss.getSheetByName(SHEET_NAME);
    if (!sh) {
      sh = ss.insertSheet(SHEET_NAME);
      sh.getRange(1, 1, sh.getMaxRows(), HEADER.length).setNumberFormat("@");  // whole columns: plain text
      sh.appendRow(HEADER);
    }
    const row = [new Date().toISOString(), s.submission_id, s.code, s.version, s.stage, s.block, s.device, s.background,
                 s.responses.length, s.started, s.finished].map(cell_).concat([body]);
    sh.appendRow(row);         // atomic: concurrent posts never write the same row
    SpreadsheetApp.flush();    // commit before the lock is released
    return reply_({ ok: true, id: s.submission_id });
  } catch (err) {
    return reply_({ ok: false, error: String(err).slice(0, 200) });
  } finally {
    if (locked) lock.releaseLock();
  }
}

function doGet() {
  return reply_({ ok: false, service: "listen-collect", error: "use POST" });
}

function reply_(o) {
  return ContentService.createTextOutput(JSON.stringify(o)).setMimeType(ContentService.MimeType.JSON);
}

function cell_(v) {
  // The summary columns are for reading only (analysis parses the json column). A leading ' keeps a value
  // that starts like a formula (= + - @, or a tab / CR before one) as text.
  const x = v === null || v === undefined ? "" : String(v).slice(0, 200);
  return /^[\s]*[=+\-@]/.test(x) || /^[\t\r]/.test(x) ? "'" + x : x;
}
