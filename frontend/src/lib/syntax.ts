export type SyntaxKind = "plain" | "kw" | "str" | "num" | "cmt" | "fn" | "type";

export interface SyntaxToken {
  kind: SyntaxKind;
  text: string;
}

const KEYWORDS = new Set([
  "def",
  "class",
  "return",
  "if",
  "elif",
  "else",
  "for",
  "while",
  "try",
  "except",
  "finally",
  "with",
  "as",
  "import",
  "from",
  "async",
  "await",
  "pass",
  "raise",
  "yield",
  "lambda",
  "and",
  "or",
  "not",
  "in",
  "is",
  "None",
  "True",
  "False",
  "function",
  "const",
  "let",
  "var",
  "export",
  "default",
  "interface",
  "type",
  "extends",
  "implements",
  "new",
  "throw",
  "catch",
  "switch",
  "case",
  "break",
  "continue",
  "null",
  "undefined",
  "true",
  "false",
  "fn",
  "pub",
  "struct",
  "enum",
  "impl",
  "trait",
  "mut",
  "match",
  "use",
  "func",
  "package",
  "defer",
  "go",
  "SELECT",
  "FROM",
  "WHERE",
  "INSERT",
  "UPDATE",
  "DELETE",
  "CREATE",
  "TABLE",
  "JOIN",
  "ON",
  "ORDER",
  "BY",
  "LIMIT",
  "INDEX",
  "AS",
  "AND",
  "OR",
]);

const TYPES = new Set([
  "str",
  "int",
  "float",
  "bool",
  "dict",
  "list",
  "tuple",
  "set",
  "Any",
  "None",
  "UUID",
  "string",
  "number",
  "boolean",
  "void",
  "Promise",
  "Record",
  "Array",
  "Map",
  "Set",
  "i32",
  "i64",
  "u32",
  "u64",
  "f32",
  "f64",
  "String",
  "Option",
  "Result",
  "error",
]);

const TOKEN_RE =
  /(\/\/.*$|#.*$|--.*$|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`|\b\d+(?:\.\d+)?\b|\b[A-Za-z_][A-Za-z0-9_]*\b)/g;

export function tokenizeCodeLine(line: string, language?: string): SyntaxToken[] {
  if (!line) return [{ kind: "plain", text: " " }];
  const lang = (language ?? "").toLowerCase();
  const isPython = lang === "python" || lang === "py";
  const isSql = lang === "sql";

  const out: SyntaxToken[] = [];
  let cursor = 0;
  TOKEN_RE.lastIndex = 0;
  let match: RegExpExecArray | null = TOKEN_RE.exec(line);

  while (match !== null) {
    if (match.index > cursor) {
      out.push({ kind: "plain", text: line.slice(cursor, match.index) });
    }
    const val = match[0];
    if (
      (val.startsWith("//") && !isPython) ||
      (val.startsWith("#") && (isPython || !lang)) ||
      (val.startsWith("--") && isSql)
    ) {
      out.push({ kind: "cmt", text: val });
    } else if (val.startsWith('"') || val.startsWith("'") || val.startsWith("`")) {
      out.push({ kind: "str", text: val });
    } else if (/^\d/.test(val)) {
      out.push({ kind: "num", text: val });
    } else if (KEYWORDS.has(val) || (isSql && KEYWORDS.has(val.toUpperCase()))) {
      out.push({ kind: "kw", text: val });
    } else if (TYPES.has(val)) {
      out.push({ kind: "type", text: val });
    } else if (line[match.index + val.length] === "(") {
      out.push({ kind: "fn", text: val });
    } else {
      out.push({ kind: "plain", text: val });
    }
    cursor = match.index + val.length;
    match = TOKEN_RE.exec(line);
  }

  if (cursor < line.length) {
    out.push({ kind: "plain", text: line.slice(cursor) });
  }
  return out;
}
