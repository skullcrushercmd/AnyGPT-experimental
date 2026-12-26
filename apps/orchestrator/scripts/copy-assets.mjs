// Copies files that tsc leaves behind into dist.
import { cpSync } from 'node:fs';

const root = new URL('..', import.meta.url);
cpSync(new URL('src/db/migrations', root), new URL('dist/db/migrations', root), { recursive: true });
cpSync(new URL('templates', root), new URL('dist/templates', root), { recursive: true });
