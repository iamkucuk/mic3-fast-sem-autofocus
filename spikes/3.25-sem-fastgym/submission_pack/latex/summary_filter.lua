-- Pandoc Lua filter for 3.25 SEM-FASTGym 2-page one-column LaTeX summary.
-- Keeps SUMMARY_2PAGE.md as the single text source while applying paper-grade
-- LaTeX structure: numbered figure/table captions placed in exact reading order ([H]),
-- cross-references, booktabs one-quantity-per-column right-aligned tables, and matched bibliography.

local stringify = pandoc.utils.stringify

-- Per-figure width presets keyed by basename (matches authored print widths in make_judge_figures.py so all text >= 7 pt).
local FIGURE_WIDTHS = {
  ["fig1_system_diagram.png"]        = "1.0\\textwidth",
  ["fig2_micrograph_sidebyside.png"] = "0.52\\textwidth",
  ["fig3_headline_comparison.png"]   = "1.0\\textwidth",
}
local DEFAULT_FIGURE_WIDTH = "1.0\\textwidth"

-- Escape plain text for raw LaTeX emission (used when constructing raw table cells).
local function latex_escape(s)
  s = s:gsub("\\", "\\textbackslash{}")
  s = s:gsub("([#$%%&_{}])", "\\%1")
  s = s:gsub("~", "\\textasciitilde{}")
  s = s:gsub("%^", "\\textasciicircum{}")
  s = s:gsub("≥", "$\\ge$")
  s = s:gsub("—", "\\textemdash{}")
  s = s:gsub("↑", "$\\uparrow$")
  s = s:gsub("↓", "$\\downarrow$")
  return s
end

-- Render a list of Pandoc Inlines to LaTeX via pandoc.write.
local function inlines_to_latex(inlines)
  local doc = pandoc.Pandoc({ pandoc.Plain(inlines) })
  local out = pandoc.write(doc, "latex")
  return (out:gsub("^%s+", ""):gsub("%s+$", ""))
end

-- Check if a block is a standalone image (Para with single Image, or Figure).
local function extract_standalone_image(block)
  if block.t == "Para" and #block.content == 1 and block.content[1].t == "Image" then
    return block.content[1].src
  elseif block.t == "Figure" then
    for _, b in ipairs(block.content) do
      if (b.t == "Plain" or b.t == "Para") and #b.content == 1 and b.content[1].t == "Image" then
        return b.content[1].src
      end
    end
  end
  return nil
end

-- Check if a Para starts with **Figure N.** or **Table N.** and return (kind, num, rest_inlines).
local function extract_caption_para(block)
  if block.t ~= "Para" or #block.content == 0 then
    return nil
  end
  local first = block.content[1]
  if first.t ~= "Strong" then
    return nil
  end
  local label_txt = stringify(first)
  local kind, num = label_txt:match("^(Figure)%s+(%d+)%.?$")
  if not kind then
    kind, num = label_txt:match("^(Table)%s+(%d+)%.?$")
  end
  if not kind then
    return nil
  end
  local rest = {}
  local idx = 2
  if block.content[idx] and (block.content[idx].t == "Space" or block.content[idx].t == "SoftBreak") then
    idx = idx + 1
  end
  for i = idx, #block.content do
    table.insert(rest, block.content[i])
  end
  return kind, tonumber(num), rest
end

-- Replace "Figure N" / "Figure Nb" / "Table N" in inline lists with Figure~\ref{fig:N} etc.
local function link_fig_table_refs(inlines)
  local out = {}
  local i = 1
  while i <= #inlines do
    local cur = inlines[i]
    if cur.t == "Str" and (cur.text:match("^%(?Figure$") or cur.text:match("^%(?Table$")) then
      local prefix = (cur.text:sub(1, 1) == "(") and "(" or ""
      local kind = cur.text:gsub("^%(", "")
      if i + 2 <= #inlines and inlines[i + 1].t == "Space" and inlines[i + 2].t == "Str" then
        local num, suffix = inlines[i + 2].text:match("^(%d+)(.*)$")
        if num then
          local tag = (kind == "Figure") and ("fig:" .. num) or ("tab:" .. num)
          table.insert(out, pandoc.RawInline("latex", prefix .. kind .. "~\\ref{" .. tag .. "}" .. latex_escape(suffix)))
          i = i + 3
        else
          table.insert(out, cur)
          i = i + 1
        end
      else
        table.insert(out, cur)
        i = i + 1
      end
    else
      if cur.t == "Strong" then
        cur.content = link_fig_table_refs(cur.content)
      elseif cur.t == "Emph" then
        cur.content = link_fig_table_refs(cur.content)
      end
      table.insert(out, cur)
      i = i + 1
    end
  end
  return out
end

-- Check if a Pandoc cell's content is entirely wrapped in Strong (**...**).
local function cell_is_bold(cell)
  if #cell.contents == 1 and (cell.contents[1].t == "Plain" or cell.contents[1].t == "Para") then
    local inl = cell.contents[1].content
    if #inl == 1 and inl[1].t == "Strong" then
      return true
    end
  end
  return false
end

-- Format an individual table cell cleanly.
local function format_cell(text, is_bold)
  local trimmed = text:gsub("^%s+", ""):gsub("%s+$", "")
  if trimmed == "-" then
    return "--"
  end
  local e = latex_escape(trimmed)
  if is_bold then
    return "\\textbf{" .. e .. "}"
  end
  return e
end

-- Convert a Pandoc Table block + caption inlines into a publication-grade booktabs table.
local function render_booktabs_table(tbl, cap_num, cap_inlines)
  local head_rows = tbl.head.rows
  local body_rows = tbl.bodies[1].body
  local headers = {}
  for _, cell in ipairs(head_rows[1].cells) do
    table.insert(headers, stringify(cell.contents))
  end

  local lines = {}
  table.insert(lines, "\\begin{summarytable}")
  if cap_inlines then
    local cap_tex = inlines_to_latex(link_fig_table_refs(cap_inlines))
    table.insert(lines, "\\caption{" .. cap_tex .. "}\\label{tab:" .. tostring(cap_num) .. "}")
  end

  -- Detect our clean 7-column one-quantity-per-column comparison table:
  -- Col 1: Controller | Cols 2-4: 50/25/15 frames (% up) | Cols 5-7: Gain vs line search, 95% interval, Volumes won
  local is_7col_comparison = (#headers == 7 and headers[2]:match("50") and headers[3]:match("25") and headers[4]:match("15"))

  if is_7col_comparison then
    table.insert(lines, "{\\sffamily\\fontsize{7.5}{8.4}\\selectfont")
    table.insert(lines, "\\setlength{\\tabcolsep}{3.8pt}")
    table.insert(lines, "\\renewcommand{\\arraystretch}{1.02}")
    table.insert(lines, "\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}X r r r r r r@{}}")
    table.insert(lines, "\\toprule")
    table.insert(lines, "\\multirow{2}{*}{\\textbf{" .. latex_escape(headers[1]) .. "}} & \\multicolumn{3}{c}{\\textbf{Exact focus (\\% $\\uparrow$)}} & \\multicolumn{3}{c}{\\textbf{Comparison vs quadratic line search}} \\\\")
    table.insert(lines, "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}")
    local sub2 = headers[2]:gsub("%s*%(.-%)%s*$", "")
    local sub3 = headers[3]:gsub("%s*%(.-%)%s*$", "")
    local sub4 = headers[4]:gsub("%s*%(.-%)%s*$", "")
    local sub5 = "Gain (pp ↑)"
    local sub6 = headers[6]
    local sub7 = headers[7]
    table.insert(lines, " & \\textbf{" .. latex_escape(sub2) .. "} & \\textbf{" .. latex_escape(sub3) .. "} & \\textbf{" .. latex_escape(sub4) .. "} & \\textbf{" .. latex_escape(sub5) .. "} & \\textbf{" .. latex_escape(sub6) .. "} & \\textbf{" .. latex_escape(sub7) .. "} \\\\")
    table.insert(lines, "\\midrule")

    local prev_bold = false
    for r_idx, row in ipairs(body_rows) do
      local row_bold = cell_is_bold(row.cells[1])
      if row_bold and not prev_bold and r_idx > 1 then
        table.insert(lines, "\\midrule")
      end
      local prefix = ""
      if row_bold then
        prefix = (r_idx == #body_rows) and "\\rowcolor{headlineTint}" or "\\rowcolor{rowTint}"
      end
      local out_cells = {}
      for c_idx = 1, #row.cells do
        local cell = row.cells[c_idx]
        local raw = stringify(cell.contents)
        local is_b = cell_is_bold(cell) or row_bold
        table.insert(out_cells, format_cell(raw, is_b))
      end
      table.insert(lines, prefix .. table.concat(out_cells, " & ") .. " \\\\")
      prev_bold = row_bold
    end

    table.insert(lines, "\\bottomrule")
    table.insert(lines, "\\end{tabularx}}")
  else
    local col_fmt = { "@{}>{\\raggedright\\arraybackslash}X" }
    for ci = 2, #headers do
      table.insert(col_fmt, ci == #headers and "r@{}" or "r")
    end
    table.insert(lines, "{\\sffamily\\fontsize{7.8}{8.8}\\selectfont")
    table.insert(lines, "\\setlength{\\tabcolsep}{4.0pt}")
    table.insert(lines, "\\renewcommand{\\arraystretch}{1.06}")
    table.insert(lines, "\\begin{tabularx}{\\textwidth}{" .. table.concat(col_fmt, " ") .. "}")
    table.insert(lines, "\\toprule")
    local hcells = {}
    for _, h in ipairs(headers) do
      table.insert(hcells, "\\textbf{" .. latex_escape(h) .. "}")
    end
    table.insert(lines, table.concat(hcells, " & ") .. " \\\\")
    table.insert(lines, "\\midrule")
    for _, row in ipairs(body_rows) do
      local row_bold = cell_is_bold(row.cells[1])
      local prefix = row_bold and "\\rowcolor{rowTint}" or ""
      local out_cells = {}
      for _, cell in ipairs(row.cells) do
        table.insert(out_cells, format_cell(stringify(cell.contents), cell_is_bold(cell) or row_bold))
      end
      table.insert(lines, prefix .. table.concat(out_cells, " & ") .. " \\\\")
    end
    table.insert(lines, "\\bottomrule")
    table.insert(lines, "\\end{tabularx}}")
  end

  table.insert(lines, "\\end{summarytable}")
  return pandoc.RawBlock("latex", table.concat(lines, "\n"))
end

-- Emit a full-width non-splitting figure block placed in exact reading order ([H]).
local function render_figure(src, cap_num, cap_inlines)
  local basename = src:match("([^/]+)$") or src
  local width = FIGURE_WIDTHS[basename] or DEFAULT_FIGURE_WIDTH
  local cap_tex = inlines_to_latex(link_fig_table_refs(cap_inlines))
  local tex = table.concat({
    "\\begin{summaryfigure}",
    "\\includegraphics[width=" .. width .. "]{" .. src .. "}",
    "\\caption{" .. cap_tex .. "}\\label{fig:" .. tostring(cap_num) .. "}",
    "\\end{summaryfigure}",
  }, "\n")
  return pandoc.RawBlock("latex", tex)
end

-- Detect which known bibliography keys are cited in the Markdown text.
local CITATION_PATTERNS = {
  { key = "batten2000",   pat = "Batten" },
  { key = "binding2013",  pat = "Binding" },
  { key = "ong1997",      pat = "Ong" },
  { key = "pattison2025", pat = "Pattison" },
  { key = "schubert2024", pat = "Schubert" },
  { key = "zhang2026",    pat = "Zhang" },
}

function Pandoc(doc)
  local meta = doc.meta
  local full_text = stringify(doc)
  local blocks = doc.blocks
  local out_blocks = {}

  local i = 1
  local fig_counter = 0
  local tab_counter = 0

  while i <= #blocks do
    local b = blocks[i]

    -- 1. Extract DRAFT banner if present at the top of the document
    if i == 1 and b.t == "Para" and stringify(b):match("^DRAFT") then
      meta["draft_banner"] = pandoc.MetaInlines(b.content)
      i = i + 1

    -- 2. Extract H1 title into document metadata
    elseif b.t == "Header" and b.level == 1 and not meta["title"] then
      meta["title"] = pandoc.MetaInlines(b.content)
      i = i + 1

    -- 3. Standalone image followed by **Figure N.** caption paragraph
    elseif extract_standalone_image(b) then
      local src = extract_standalone_image(b)
      fig_counter = fig_counter + 1
      local cap_num = fig_counter
      local cap_inlines = {}
      if i + 1 <= #blocks then
        local kind, num, rest = extract_caption_para(blocks[i + 1])
        if kind == "Figure" then
          cap_num = num or fig_counter
          cap_inlines = rest
          i = i + 2
        else
          i = i + 1
        end
      else
        i = i + 1
      end
      table.insert(out_blocks, render_figure(src, cap_num, cap_inlines))

    -- 4. **Table N.** caption paragraph followed by a Table block
    elseif b.t == "Para" and i + 1 <= #blocks and blocks[i + 1].t == "Table" then
      local kind, num, rest = extract_caption_para(b)
      if kind == "Table" then
        tab_counter = tab_counter + 1
        local cap_num = num or tab_counter
        table.insert(out_blocks, render_booktabs_table(blocks[i + 1], cap_num, rest))
        i = i + 2
      else
        b.content = link_fig_table_refs(b.content)
        table.insert(out_blocks, b)
        i = i + 1
      end

    -- 5. Standalone Table without preceding caption paragraph
    elseif b.t == "Table" then
      tab_counter = tab_counter + 1
      table.insert(out_blocks, render_booktabs_table(b, tab_counter, nil))
      i = i + 1

    -- 6. Level-2 section headers: render unnumbered \section*{...} (Markdown already numbers them)
    elseif b.t == "Header" and b.level == 2 then
      local title_tex = inlines_to_latex(b.content)
      table.insert(out_blocks, pandoc.RawBlock("latex", "\\section*{" .. title_tex .. "}"))
      i = i + 1

    -- 7. Normal prose paragraphs (single column, exact Markdown reading order)
    elseif b.t == "Para" then
      b.content = link_fig_table_refs(b.content)
      table.insert(out_blocks, b)
      i = i + 1

    else
      table.insert(out_blocks, b)
      i = i + 1
    end
  end

  -- Collect cited bibliography keys in deterministic order
  local cited = {}
  for _, entry in ipairs(CITATION_PATTERNS) do
    if full_text:find(entry.pat, 1, true) then
      table.insert(cited, entry.key)
    end
  end
  if #cited > 0 then
    meta["has_references"] = true
    meta["nocite_cmd"] = pandoc.MetaBlocks({
      pandoc.RawBlock("latex", "\\nocite{" .. table.concat(cited, ",") .. "}")
    })
  end

  return pandoc.Pandoc(out_blocks, meta)
end
