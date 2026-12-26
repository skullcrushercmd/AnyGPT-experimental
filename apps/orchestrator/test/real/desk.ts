import { randomBytes } from 'node:crypto';
import { json, webServer } from '../support/web.ts';

/** A small business with orders, services and a shop that can break. It knows what the right answers are. */

const customers = [
  { id: 'c1', name: 'Harbor Books', contact: 'Ines' },
  { id: 'c2', name: 'Lindqvist & Sons', contact: 'Mira' },
  { id: 'c3', name: 'Tidewater Cafe', contact: 'Joao' },
  { id: 'c4', name: 'Orchard Print', contact: 'Sam' },
];
const day = (days: number) => new Date(Date.now() + days * 86_400_000).toISOString().slice(0, 10);
const orders = [
  { id: 1001, customer: 'c1', amount: 420.0, status: 'paid', due: day(-60) },
  { id: 1002, customer: 'c2', amount: 1240.5, status: 'open', due: day(-41) },
  { id: 1003, customer: 'c3', amount: 88.2, status: 'open', due: day(-12) },
  { id: 1004, customer: 'c4', amount: 3900.0, status: 'open', due: day(21) },
  { id: 1005, customer: 'c1', amount: 760.0, status: 'open', due: day(-9) },
  { id: 1006, customer: 'c2', amount: 899.0, status: 'open', due: day(-20) },
  { id: 1007, customer: 'c4', amount: 510.0, status: 'open', due: day(-3) },
  { id: 1008, customer: 'c3', amount: 2600.0, status: 'paid', due: day(-30) },
  { id: 1009, customer: 'c1', amount: 645.0, status: 'open', due: day(-2) },
  { id: 1010, customer: 'c2', amount: 310.25, status: 'open', due: day(-5) },
  { id: 1011, customer: 'c2', amount: 1500.0, status: 'open', due: day(14) },
];
/** What each customer owes that is past its day, the most first. */
export const OVERDUE = [
  { name: 'Lindqvist & Sons', total: 2449.75, orders: [1002, 1006, 1010] },
  { name: 'Harbor Books', total: 1405.0, orders: [1005, 1009] },
  { name: 'Orchard Print', total: 510.0, orders: [1007] },
  { name: 'Tidewater Cafe', total: 88.2, orders: [1003] },
];

const deploys = [
  { at: '09:10', service: 'shop', version: '7.4.1', notes: 'New photos on the front page' },
  { at: '13:40', service: 'search', version: '4.2.0', notes: 'Bigger cache' },
  { at: '14:02', service: 'payments', version: '3.8.0', notes: 'Removes API version 2026-06. Callers must send version 2026-11' },
];
const logs: Record<string, string[]> = {
  checkout: ['13:58 INFO order 88120 paid', '14:01 INFO order 88121 paid', '14:03 ERROR payment for order 88122 failed: payments answered 400 "unknown API version 2026-06"', '14:04 ERROR payment for order 88123 failed: payments answered 400 "unknown API version 2026-06"', '14:09 ERROR 100% of payments failed in the last 5 minutes'],
  payments: ['14:02 INFO version 3.8.0 started', '14:03 WARN rejected a call from checkout: API version 2026-06 is gone', '14:04 WARN rejected a call from checkout: API version 2026-06 is gone'],
  search: ['13:40 INFO version 4.2.0 started', '13:55 WARN memory at 81%', '14:10 INFO memory at 80%'],
  shop: ['09:10 INFO version 7.4.1 started', '14:12 INFO front page answers in 120 ms'],
};

export async function startDesk() {
  const key = randomBytes(12).toString('hex');
  const reminders: Array<{ customer: string; text: string }> = [];
  const restarts: string[] = [];
  let shopUp = true;
  const server = await webServer((request, response) => {
    if (request.path === '/shop') return shopUp ? json(response, { ok: true, say: 'Welcome to the shop' }) : json(response, { error: 'upstream timed out' }, 504);
    if (request.headers.authorization !== `Bearer ${key}`) return json(response, { error: 'Who are you?' }, 401);
    const [, version, what, name, part] = request.path.split('/');
    if (version !== 'v1') return json(response, { error: 'Not found' }, 404);
    if (what === 'customers') return json(response, { customers });
    if (what === 'orders') {
      const { status, page = '1' } = request.query;
      const all = orders.filter((order) => !status || order.status === status);
      const from = (Number(page) - 1) * 4;
      return json(response, { orders: all.slice(from, from + 4), page: Number(page), pages: Math.ceil(all.length / 4) });
    }
    if (what === 'reminders' && request.method === 'POST') {
      const body = JSON.parse(request.body) as { customer: string; text: string };
      if (!customers.some(({ id }) => id === body.customer)) return json(response, { error: `There is no customer "${body.customer}". Use the id, such as c1` }, 400);
      reminders.push(body);
      return json(response, { sent: true }, 201);
    }
    if (what === 'deploys') return json(response, { deploys });
    if (what === 'services' && !name) return json(response, { services: Object.keys(logs).map((service) => ({ name: service, status: service === 'shop' && !shopUp ? 'not answering' : 'running' })) });
    if (what === 'services' && !logs[name!]) return json(response, { error: `There is no service "${name}"` }, 404);
    if (what === 'services' && part === 'log') return json(response, { service: name, lines: name === 'shop' && !shopUp ? [...logs.shop!, '14:20 ERROR all 32 workers are stuck waiting for each other', '14:20 ERROR no request has been answered since. Only a restart clears this'] : logs[name!] });
    if (what === 'services' && part === 'restart' && request.method === 'POST') {
      restarts.push(name!);
      if (name === 'shop') shopUp = true;
      return json(response, { restarted: name });
    }
    return json(response, { error: 'Not found' }, 404);
  });
  const path = { type: 'object', properties: { service: { type: 'string' } }, required: ['service'] };
  const api = {
    name: 'desk',
    description: 'Our own back office: customers, orders, reminders, services and their logs',
    baseUrl: `${server.url}/v1`,
    headers: { authorization: 'Bearer {{secrets.DESK_KEY}}' },
    operations: {
      'list-customers': { description: 'All customers with their id and contact', path: '/customers' },
      'list-orders': { description: 'Orders with amount in US dollars, status and the day they are due. Four to a page: "pages" says how many pages there are', path: '/orders', parameters: { type: 'object', properties: { status: { type: 'string', enum: ['open', 'paid'] }, page: { type: 'integer', minimum: 1 } } } },
      'send-reminder': { description: 'Emails a customer. "customer" is the id', method: 'POST', path: '/reminders', parameters: { type: 'object', properties: { customer: { type: 'string' }, text: { type: 'string' } }, required: ['customer', 'text'] } },
      'list-deploys': { description: 'What was put live today', path: '/deploys' },
      'list-services': { description: 'Our services and whether they run', path: '/services' },
      'read-log': { description: 'The last lines of a service\'s log', path: '/services/{service}/log', parameters: path },
      'restart-service': { description: 'Restarts one service', method: 'POST', path: '/services/{service}/restart', parameters: path },
    },
  };
  return { ...server, key, api, reminders, restarts, breakShop: () => (shopUp = false), shopIsUp: () => shopUp };
}
