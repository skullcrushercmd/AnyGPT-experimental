// Builds the web page. Nothing but TypeScript is needed:
// every file is translated on its own, and the browser loads them as modules.
import { createHash } from 'node:crypto';
import { createRequire } from 'node:module';
import { cp, mkdir, readdir, readFile, rename, rm, writeFile } from 'node:fs/promises';
import { dirname, join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';
import ts from 'typescript';

const root = fileURLToPath(new URL('..', import.meta.url));
const out = join(root, 'dist/web');
const require = createRequire(import.meta.url);

const translate = (code, fileName, options) => ts.transpileModule(code, { fileName, compilerOptions: { target: ts.ScriptTarget.ES2023, module: ts.ModuleKind.ESNext, verbatimModuleSyntax: true, rewriteRelativeImportExtensions: true, ...options } }).outputText;

async function files(folder) {
  const found = [];
  for (const entry of await readdir(folder, { withFileTypes: true })) {
    const path = join(folder, entry.name);
    if (entry.isDirectory()) found.push(...(await files(path)));
    else found.push(path);
  }
  return found;
}

await rm(out, { recursive: true, force: true });
await mkdir(join(out, 'assets'), { recursive: true });
for (const name of ['icon.svg', 'app.webmanifest']) await cp(join(root, 'web', name), join(out, name));
await cp(join(root, 'web/style.css'), join(out, 'assets/style.css'));

// Hono brings a small stand-in for React. Take along just the files the page needs.
const runtime = require.resolve('hono/jsx/dom').replace(/([\\/])cjs[\\/]/, '$1');
const honoDist = join(dirname(runtime), '../..');
const wanted = new Set();
async function take(path) {
  if (wanted.has(path)) return;
  wanted.add(path);
  const code = await readFile(path, 'utf8');
  const target = join(out, 'assets/hono', relative(honoDist, path));
  await mkdir(dirname(target), { recursive: true });
  await writeFile(target, code);
  for (const [, from] of code.matchAll(/(?:from|import)\s*["'](\.[^"']+)["']/g)) await take(join(dirname(path), from));
}
const modules = { 'hono/jsx/dom/jsx-runtime': 'jsx/dom/jsx-runtime.js', 'hono/jsx/dom': 'jsx/dom/index.js' };
for (const file of Object.values(modules)) await take(join(honoDist, file));

for (const path of await files(join(root, 'web/src'))) {
  let code = translate(await readFile(path, 'utf8'), path, { jsx: ts.JsxEmit.ReactJSX, jsxImportSource: 'hono/jsx/dom' });
  for (const [name, file] of Object.entries(modules)) code = code.replaceAll(new RegExp(`(["'])${name}\\1`, 'g'), `"./hono/${file}"`);
  const left = /^(?:import|export)[^"';]*from\s*["'](?!\.)([^"']+)["']/m.exec(code);
  if (left) throw new Error(`${relative(root, path)} loads "${left[1]}", which the browser can't find`);
  await writeFile(join(out, 'assets', relative(join(root, 'web/src'), path).replace(/\.tsx?$/, '.js')), code);
}

// Browsers keep the files for good, so a new version needs a new address.
const assets = (await files(join(out, 'assets'))).sort();
const hash = createHash('sha256');
for (const path of assets) hash.update(relative(out, path)).update(await readFile(path));
const version = hash.digest('hex').slice(0, 12);
await rename(join(out, 'assets'), join(out, version));
await mkdir(join(out, 'assets'));
await rename(join(out, version), join(out, 'assets', version));
const scripts = assets.map((path) => relative(join(out, 'assets'), path).replaceAll('\\', '/')).filter((path) => path.endsWith('.js') && path !== 'app.js');
const page = (await readFile(join(root, 'web/index.html'), 'utf8'))
  .replaceAll('/assets/', `/assets/${version}/`)
  // Named up front, so that the browser needn't find them one after the other.
  .replace('  </head>', `${scripts.map((path) => `    <link rel="modulepreload" href="/assets/${version}/${path}" />\n`).join('')}  </head>`);
await writeFile(join(out, 'index.html'), page);
console.log(`Built the web page: ${(await files(out)).length} files`);
