// Converts an SVG figure to a vector PDF of the same size, with the Chrome that renders
// the mermaid diagrams: node svg2pdf.mjs PUPPETEER_CONFIG IN.svg OUT.pdf
import { readFileSync, writeFileSync } from "node:fs";
import puppeteer from "puppeteer";

const [config, input, output] = process.argv.slice(2);
const svg = readFileSync(input, "utf8");
const [, width, height] = svg.match(/<svg[^>]*\swidth="([\d.]+)"[^>]*\sheight="([\d.]+)"/);
const browser = await puppeteer.launch(JSON.parse(readFileSync(config, "utf8")));
const page = await browser.newPage();
await page.setContent(`<!DOCTYPE html><html><head><style>@page{margin:0}html,body{margin:0}svg{display:block}</style></head><body>${svg}</body></html>`);
writeFileSync(output, await page.pdf({ width: `${width}px`, height: `${height}px`, printBackground: true, pageRanges: "1" }));
await browser.close();
