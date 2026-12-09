--[==[
Turns wiki pages into chapters of one document.

- Every page is a Div with class `wikipage` and attribute `page`. Header ids inside it
  are prefixed with the page name, so equal headings on different pages stay distinct.
- Links between pages (`Page`, `Page#anchor`, `#anchor`, `[[Page]]`) become internal
  references when the target page is in the manual, and links to the online wiki
  otherwise.
- Table columns get widths from their content, code blocks wrap, and inline code may
  break after `_`, `/`, `.` and `-`.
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

local function size_columns(tbl)
  local columns = #tbl.colspecs
  local longest = {}
  for i = 1, columns do longest[i] = 4 end
  local function measure(rows)
    for _, row in ipairs(rows) do
      for i, cell in ipairs(row.cells) do
        if i <= columns then
          longest[i] = math.max(longest[i], math.min(cell_length(cell), 90))
        end
      end
    end
  end
  measure(tbl.head.rows)
  for _, body in ipairs(tbl.bodies) do measure(body.body) end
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
  for i = 1, columns do
    tbl.colspecs[i] = { tbl.colspecs[i][1], weights[i] / sum }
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

local function process_page(div)
  local page = div.attributes.page
  local seen = {}
  drop_navigation(div)
  return div:walk({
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
end

function Pandoc(doc)
  for _, name in ipairs(doc.meta["manual-pages"] or {}) do
    manual_pages[pandoc.utils.stringify(name)] = true
  end
  wiki_url = pandoc.utils.stringify(doc.meta["wiki-url"] or "")
  doc.blocks = doc.blocks:walk({
    Div = function(div)
      if div.classes:includes("wikipage") then
        return process_page(div).content
      end
    end,
  })
  return doc
end
