--[==[
Turns wiki pages into chapters of one document.

- Every page is a Div with class `wikipage` and attribute `page`. Header ids inside it
  are prefixed with the page name, so equal headings on different pages stay distinct.
- Links between pages (`Page`, `Page#anchor`, `#anchor`, `[[Page]]`) become internal
  references when the target page is in the manual, and links to the online wiki
  otherwise.
- Table columns get widths from their content, code blocks wrap, and inline code may
  break after `_`, `/`, `.` and `-`.
- Every table and diagram is numbered and captioned with the heading it stands under, or
  with the text of a `<!-- pdf:caption ... -->` comment right before it. The paragraph that
  leads into it with a colon, or the last item of a list that does, refers to it by number;
  a float without one is reported, as every float must be referred to. Short tables float
  to the top of a page; long ones stay in place and break across pages. A diagram after
  `<!-- pdf:place b -->` goes to the bottom of a page instead.
- A part of a page that build.py moved to an appendix is a Div of its own with the same
  `page`, so its anchors and links are the page's, and a `label` for its floats.
- A page is a chapter or a section (build.py). Its own `##` headings become unnumbered
  subsections, left out of the table of contents, and `###` and deeper become paragraphs
  that open with the heading in bold, so the manual numbers only chapters and sections (x.y).
]==]

local manual_pages = {}
local wiki_url = ""

local function page_name(target)
  return (target:gsub(" ", "-"))
end

local function is_external(target)
  return target:match("^%a[%w+.-]*:") ~= nil
end

local function internal(page, anchor)
  if anchor == nil or anchor == "" then
    return "#" .. page
  end
  return "#" .. page .. "--" .. anchor
end

local function retarget(link, current)
  local target = link.target
  if link.classes:includes("wikilink") then
    target = page_name(target)
  end
  if is_external(target) then
    return link
  end
  local page, anchor = target:match("^([^#]*)#?(.*)$")
  if page == "" then
    page = current
  end
  if manual_pages[page] then
    link.target = internal(page, anchor)
  else
    link.target = wiki_url .. "/" .. page .. (anchor ~= "" and ("#" .. anchor) or "")
  end
  link.classes = pandoc.List()
  return link
end

-- LaTeX for inline code that may break after separators.
local special = {
  ["\\"] = "\\textbackslash{}", ["{"] = "\\{", ["}"] = "\\}", ["$"] = "\\$", ["&"] = "\\&",
  ["#"] = "\\#", ["%"] = "\\%", ["~"] = "\\textasciitilde{}", ["^"] = "\\textasciicircum{}",
  ["_"] = "\\_", ["<"] = "\\textless{}", [">"] = "\\textgreater{}", ["'"] = "\\textquotesingle{}",
  ["`"] = "\\textasciigrave{}", ["-"] = "-{}",
}
local breakable = {
  ["_"] = true, ["/"] = true, ["."] = true, ["-"] = true, [","] = true, [";"] = true, [":"] = true,
  ["["] = true, ["]"] = true, ["("] = true, ["@"] = true, ["="] = true, ['"'] = true, ["|"] = true,
}

local function breakable_code(text)
  local out = {}
  local previous = ""
  for _, c in utf8.codes(text) do
    local ch = utf8.char(c)
    if ch:match("%u") and previous:match("%l") then
      out[#out + 1] = "\\allowbreak{}" -- between the words of a camelCase name
    end
    out[#out + 1] = special[ch] or ch
    if breakable[ch] then
      out[#out + 1] = "\\allowbreak{}"
    end
    previous = ch
  end
  return pandoc.RawInline("latex", "\\texttt{" .. table.concat(out) .. "}")
end

local function cell_length(cell)
  local n = 0
  for _, block in ipairs(cell.contents) do
    n = math.max(n, utf8.len(pandoc.utils.stringify(block)) or 0)
  end
  return n
end

local function word_length(cell)
  local n = 0
  for word in pandoc.utils.stringify(cell.contents):gmatch("%S+") do
    n = math.max(n, utf8.len(word) or 0)
  end
  return n
end

-- A header may wrap, so only its longest word widens its column.
local function size_columns(tbl)
  local columns = #tbl.colspecs
  local longest = {}
  for i = 1, columns do longest[i] = 4 end
  local function measure(rows, length)
    for _, row in ipairs(rows) do
      for i, cell in ipairs(row.cells) do
        if i <= columns then
          longest[i] = math.max(longest[i], math.min(length(cell), 90))
        end
      end
    end
  end
  measure(tbl.head.rows, word_length)
  for _, body in ipairs(tbl.bodies) do measure(body.body, cell_length) end
  local total = 0
  for i = 1, columns do total = total + longest[i] end
  if total <= 70 then
    return tbl -- narrow tables keep their natural widths
  end
  local weights, sum = {}, 0
  for i = 1, columns do
    weights[i] = math.max(longest[i], total * 0.08)
    sum = sum + weights[i]
  end
  -- No column narrower than its longest unbreakable word (about 110 characters of table text fill the
  -- line); the columns above that floor share what is left.
  local floor, fixed, free = {}, 0, 0
  for i = 1, columns do
    local word = 0
    local rows = {}
    for _, row in ipairs(tbl.head.rows) do rows[#rows + 1] = row end
    for _, body in ipairs(tbl.bodies) do
      for _, row in ipairs(body.body) do rows[#rows + 1] = row end
    end
    do
      for _, row in ipairs(rows) do
        if row.cells[i] then
          -- Inline code counts only up to where it may break (breakable_code), its
          -- characters as wider ones; a field keeps its `.text`.
          pandoc.walk_block(pandoc.Div(row.cells[i].contents), {
            -- LaTeX breaks a word after its hyphens, so only the pieces between them count.
            Str = function(str)
              for piece in str.text:gmatch("[^%-]+%-?") do word = math.max(word, utf8.len(piece) or 0) end
            end,
            Code = function(code)
              local text = code.text:gsub("(%l)(%u)", "%1 %2"):gsub("[_/%-,;:%[%]%(@=\"|]", " ")
              for piece in text:gmatch("%S+") do
                word = math.max(word, math.ceil((utf8.len(piece) or 0) * 1.2))
              end
            end,
          })
        end
      end
    end
    floor[i] = (word + 2) / 110
    if weights[i] / sum < floor[i] then fixed = fixed + floor[i] else free = free + weights[i] end
  end
  for i = 1, columns do
    local share = weights[i] / sum < floor[i] and floor[i] or (1 - fixed) * weights[i] / free
    tbl.colspecs[i] = { tbl.colspecs[i][1], share }
  end
  return tbl
end

-- The anchor GitHub gives a heading: lowercase, punctuation removed, spaces as dashes.
local function github_slug(inlines)
  local text = pandoc.text.lower(pandoc.utils.stringify(inlines))
  local out = {}
  for _, c in utf8.codes(text) do
    local ch = utf8.char(c)
    if c > 127 or ch:match("[%w_-]") then
      out[#out + 1] = ch
    elseif ch == " " then
      out[#out + 1] = "-"
    end
  end
  return table.concat(out)
end

-- A list made only of links to the page's own headings: the wiki's in-page navigation,
-- which the PDF's table of contents replaces.
local function is_navigation(block)
  if block.t ~= "BulletList" then return false end
  for _, item in ipairs(block.content) do
    for _, b in ipairs(item) do
      if b.t == "BulletList" then
        if not is_navigation(b) then return false end
      elseif b.t == "Plain" or b.t == "Para" then
        if #b.content ~= 1 or b.content[1].t ~= "Link" or not b.content[1].target:match("^#") then
          return false
        end
      else
        return false
      end
    end
  end
  return true
end

local function drop_navigation(div)
  for i, block in ipairs(div.content) do
    if block.t == "Header" and block.level > 1 then return end
    if is_navigation(block) then
      div.content:remove(i)
      return
    end
  end
end

local function latex_inlines(inlines)
  local tex = pandoc.write(pandoc.Pandoc({ pandoc.Plain(inlines) }), "latex")
  return (tex:gsub("%s+$", ""))
end

local function replace_plain(text, old, new)
  local i, j = text:find(old, 1, true)
  if not i then return text, false end
  return text:sub(1, i - 1) .. new .. text:sub(j + 1), true
end

-- Gives each table and diagram a caption and a label; `prefix` keeps the labels of a
-- page's appendix parts apart from those of the page itself.
local function caption_floats(div, page, prefix)
  local heading, explicit, place, n = nil, nil, nil, 0
  local function take()
    local caption = explicit or heading or pandoc.Inlines(page:gsub("-", " "))
    explicit = nil
    n = n + 1
    return latex_inlines(caption), n
  end
  return div:walk({
    traverse = "topdown",
    Header = function(h)
      heading = h.content
    end,
    RawBlock = function(r)
      if r.format == "html" then
        local text = r.text:match("^%s*<!%-%-%s*pdf:caption%s+(.-)%s*%-%->%s*$")
        if text then
          explicit = pandoc.read(text, "commonmark_x").blocks[1].content:walk({
            Code = function(c) return breakable_code(c.text) end,
          })
          return {}
        end
        local where = r.text:match("^%s*<!%-%-%s*pdf:place%s+(%a+)%s*%-%->%s*$")
        if where then
          place = where
          return {}
        end
      elseif r.format == "latex" and r.text:match("^\\manualdiagram") then
        local caption, k = take()
        local label = "fig:" .. prefix .. ":" .. k
        local text = (r.text:gsub("%s+$", ""))
        if place then
          text = text:gsub("^\\manualdiagram", "\\manualdiagram[" .. place .. "]")
          place = nil
        end
        return pandoc.RawBlock("latex", text .. "{" .. caption .. "}{" .. label .. "}")
      end
    end,
    Table = function(t)
      local caption, k = take()
      t.identifier = "tbl:" .. prefix .. ":" .. k
      t.attributes["caption-latex"] = caption
      return t
    end,
  })
end

local function float_of(block)
  if block.t == "Table" and block.identifier:match("^tbl:") then
    return "Table", block.identifier
  elseif block.t == "RawBlock" and block.format == "latex" then
    local label = block.text:match("^\\manualdiagram.*{(fig:[^}]*)}$")
    if label then return "Figure", label end
  end
end

-- The paragraph that leads into a float: the block before it, or the last paragraph of
-- the last item when that block is a list.
local function lead_in(block)
  if block.t == "Para" or block.t == "Plain" then return block end
  if (block.t == "BulletList" or block.t == "OrderedList") and #block.content > 0 then
    local item = block.content[#block.content]
    local last = item[#item]
    if last and (last.t == "Para" or last.t == "Plain") then return last end
  end
end

-- "... these settings:" before a table becomes "... these settings (Table 9.4):".
local function refer(para, kind, label)
  local last = para.content[#para.content]
  if not (last and last.t == "Str" and last.text:match(":$")) then return false end
  last.text = last.text:sub(1, -2)
  local ref = pandoc.RawInline("latex", "(\\hyperref[" .. label .. "]{" .. kind .. "~\\ref*{" .. label .. "}})")
  if last.text == "" then para.content:remove() end
  para.content:extend({ pandoc.Space(), ref, pandoc.Str(":") })
  return true
end

-- A table taller than this many lines of text breaks across pages instead of floating.
local FLOAT_LINES = 30
local CHARS_PER_LINE = 100

local function estimated_lines(tbl)
  local widths = {}
  for i, spec in ipairs(tbl.colspecs) do
    widths[i] = type(spec[2]) == "number" and spec[2] or nil
  end
  local lines = 0
  local function count(rows)
    for _, row in ipairs(rows) do
      local tallest = 1
      for i, cell in ipairs(row.cells) do
        if widths[i] then
          local text = pandoc.utils.stringify(cell.contents)
          tallest = math.max(tallest, math.ceil(utf8.len(text) / (CHARS_PER_LINE * widths[i])))
        end
      end
      lines = lines + tallest
    end
  end
  count(tbl.head.rows)
  for _, body in ipairs(tbl.bodies) do count(body.body) end
  return lines
end

-- A row with a bold cell and an empty last cell heads a group of rows: mark it, so a
-- rule can follow it.
local GROUP_MARK = "\\manualgroupmark{}"
local function mark_groups(tbl)
  for _, body in ipairs(tbl.bodies) do
    for _, row in ipairs(body.body) do
      local cells = row.cells
      local bold
      for _, cell in ipairs(cells) do
        local blocks = cell.contents
        if not bold and #blocks == 1 and blocks[1].content and #blocks[1].content == 1
            and blocks[1].content[1].t == "Strong" then
          bold = blocks[1]
        end
      end
      if bold and #cells > 1 and #cells[#cells].contents == 0 then
        bold.content:insert(pandoc.RawInline("latex", GROUP_MARK))
      end
    end
  end
end

local function table_latex(tbl)
  local label, caption = tbl.identifier, tbl.attributes["caption-latex"]
  local floats = estimated_lines(tbl) <= FLOAT_LINES
  tbl.attr = pandoc.Attr()
  mark_groups(tbl)
  local tex = pandoc.write(pandoc.Pandoc({ tbl }), "latex")
  -- The mark's row ends at the first row end after it; a rule follows that row.
  local mark = GROUP_MARK:gsub("%p", "%%%0")
  tex = tex:gsub(mark .. "(.-)\\\\\n", "%1\\\\\n\\midrule\\noalign{}\n")
  -- pandoc marks an uncaptioned table as not counted; these all have captions.
  tex = tex:gsub("\\def\\LTcaptype{none}[^\n]*\n", "")
  local caption_row = "\\caption{" .. caption .. "}\\label{" .. label .. "}\\tabularnewline\n"
  if floats then
    tex = replace_plain(tex, "\\begin{longtable}[]{", "\\begin{tabular}{")
    tex = replace_plain(tex, "\\bottomrule\\noalign{}\n\\endlastfoot\n", "")
    tex = replace_plain(tex, "\\endhead\n", "")
    tex = replace_plain(tex, "\\end{longtable}", "\\bottomrule\\noalign{}\n\\end{tabular}")
    return pandoc.RawBlock("latex", "\\begin{manualtable}\n\\caption{" .. caption .. "}\\label{" .. label
      .. "}\n" .. tex .. "\\end{manualtable}")
  end
  -- The caption heads the first page; later pages repeat only the column headings.
  local head_start = tex:find("\\toprule", 1, true)
  local head_end = select(2, tex:find("\\endhead\n", 1, true))
  if head_start and head_end then
    local head = tex:sub(head_start, head_end)
    local first = head:gsub("\\endhead\n$", "\\endfirsthead\n")
    tex = tex:sub(1, head_start - 1) .. caption_row .. first .. head .. tex:sub(head_end + 1)
  else
    tex = tex:gsub("(@{}}\n)", "%1" .. caption_row:gsub("%%", "%%%%"), 1)
  end
  return pandoc.RawBlock("latex", tex)
end

local function run_in_lead(header)
  local content = header.content:clone()
  if not pandoc.utils.stringify(content):match("[.?!:]$") then
    content:insert(pandoc.Str("."))
  end
  return pandoc.List({ pandoc.Span({}, pandoc.Attr(header.identifier)), pandoc.Strong(content) })
end

-- References, tables as LaTeX, and deep headings as bold lead-ins, in one list of blocks.
local function finish_blocks(blocks)
  for i = 1, #blocks do
    local kind, label = float_of(blocks[i])
    if kind then
      local para = i > 1 and lead_in(blocks[i - 1])
      if not (para and refer(para, kind, label)) then
        io.stderr:write("wiki.lua: " .. kind .. " " .. label .. " has no lead-in ending with a colon\n")
      end
    end
  end
  local out, i = pandoc.List(), 1
  while i <= #blocks do
    local block = blocks[i]
    local own = block.t == "Header" and block.identifier:find("--", 1, true)
    if own and block.level == 2 then
      block.level = 3
      block.classes:extend({ "unnumbered", "unlisted" })
    elseif own and block.level >= 3 then
      local lead = run_in_lead(block)
      local following = blocks[i + 1]
      if following and following.t == "Para" then
        following.content = lead .. pandoc.List({ pandoc.Space() }) .. following.content
        block, i = following, i + 1
      else
        block = pandoc.Para(lead)
      end
    elseif block.t == "Table" and block.identifier:match("^tbl:") then
      block = table_latex(block)
    end
    out:insert(block)
    i = i + 1
  end
  return out
end

local function process_page(div)
  local page = div.attributes.page
  local seen = {}
  drop_navigation(div)
  local result = div:walk({
    traverse = "topdown",
    Header = function(h)
      if h.identifier ~= page then
        -- Anchors are unique per page, as on GitHub; pandoc's own ids are unique per book.
        local slug = github_slug(h.content)
        local n = seen[slug]
        seen[slug] = (n or -1) + 1
        if n then slug = slug .. "-" .. (n + 1) end
        h.identifier = page .. "--" .. slug
      end
      h.content = h.content:walk({ Link = function(l) return l.content end })
      return h, false
    end,
    Link = function(l) return retarget(l, page) end,
    Code = function(c) return breakable_code(c.text) end,
    RawInline = function(r)
      if r.format == "html" and r.text:match("^<br%s*/?>$") then
        return pandoc.RawInline("latex", "\\newline{}")
      end
    end,
    CodeBlock = function(cb)
      if #cb.classes == 0 then cb.classes:insert("text") end
      return cb
    end,
    Table = size_columns,
  })
  result = caption_floats(result, page, div.attributes.label or page)
  return result:walk({ Blocks = finish_blocks })
end

-- A link from the body into a part moved to the appendix names the appendix, as the
-- reader of the printed manual cannot follow it.
local function point_to_appendix(blocks, moved)
  return pandoc.Blocks(blocks):walk({
    Link = function(l)
      local chapter = moved[l.target:match("^#(.*)$") or ""]
      if chapter then
        return { l, pandoc.Space(), pandoc.Str("(Appendix"), pandoc.Space(),
                 pandoc.RawInline("latex", "\\ref{" .. chapter .. "}"), pandoc.Str(")") }
      end
    end,
  })
end

function Pandoc(doc)
  for _, name in ipairs(doc.meta["manual-pages"] or {}) do
    manual_pages[pandoc.utils.stringify(name)] = true
  end
  wiki_url = pandoc.utils.stringify(doc.meta["wiki-url"] or "")
  -- Each top-level block, and whether it came from a part moved to the appendix.
  local pieces, moved = {}, {}
  for _, block in ipairs(doc.blocks) do
    if block.t == "Div" and block.classes:includes("wikipage") then
      local chapter = block.attributes.appendix
      local content = process_page(block).content
      if chapter then
        pandoc.Blocks(content):walk({ Header = function(h) moved[h.identifier] = chapter end })
      end
      table.insert(pieces, { blocks = content, in_appendix = chapter ~= nil })
    else
      table.insert(pieces, { blocks = pandoc.Blocks({ block }), in_appendix = false })
    end
  end
  local out = pandoc.List()
  for _, piece in ipairs(pieces) do
    out:extend(piece.in_appendix and piece.blocks or point_to_appendix(piece.blocks, moved))
  end
  doc.blocks = out
  return doc
end
