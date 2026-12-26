import { lookup as dnsLookup } from 'node:dns';
import { BlockList, isIP, type LookupFunction } from 'node:net';
import { AppError } from '../errors.ts';

const PRIVATE: Array<[string, number, 'ipv4' | 'ipv6']> = [
  ['0.0.0.0', 8, 'ipv4'],
  ['10.0.0.0', 8, 'ipv4'],
  ['100.64.0.0', 10, 'ipv4'],
  ['127.0.0.0', 8, 'ipv4'],
  ['169.254.0.0', 16, 'ipv4'],
  ['172.16.0.0', 12, 'ipv4'],
  ['192.0.0.0', 24, 'ipv4'],
  ['192.0.2.0', 24, 'ipv4'],
  ['192.168.0.0', 16, 'ipv4'],
  ['198.18.0.0', 15, 'ipv4'],
  ['198.51.100.0', 24, 'ipv4'],
  ['203.0.113.0', 24, 'ipv4'],
  ['224.0.0.0', 4, 'ipv4'],
  ['240.0.0.0', 4, 'ipv4'],
  ['::', 128, 'ipv6'],
  ['::1', 128, 'ipv6'],
  ['64:ff9b::', 96, 'ipv6'],
  ['64:ff9b:1::', 48, 'ipv6'],
  ['100::', 64, 'ipv6'],
  ['2001::', 23, 'ipv6'],
  ['2001:db8::', 32, 'ipv6'],
  ['2002::', 16, 'ipv6'],
  ['fc00::', 7, 'ipv6'],
  ['fe80::', 10, 'ipv6'],
  ['fec0::', 10, 'ipv6'],
  ['ff00::', 8, 'ipv6'],
];

const blocked = new BlockList();
for (const [address, bits, family] of PRIVATE) blocked.addSubnet(address, bits, family);

/** The IPv4 address inside ::ffff:a.b.c.d, in either way of writing it. */
function embeddedV4(address: string): string | undefined {
  const dotted = /^::(?:ffff:(?:0:)?)?(\d+\.\d+\.\d+\.\d+)$/i.exec(address);
  if (dotted) return dotted[1];
  const hex = /^::ffff:(?:0:)?([0-9a-f]{1,4}):([0-9a-f]{1,4})$/i.exec(address);
  if (!hex) return undefined;
  const high = Number.parseInt(hex[1]!, 16);
  const low = Number.parseInt(hex[2]!, 16);
  return `${high >> 8}.${high & 255}.${low >> 8}.${low & 255}`;
}

export function isPrivate(address: string): boolean {
  const v4 = embeddedV4(address);
  if (v4) return blocked.check(v4, 'ipv4');
  const family = isIP(address);
  if (family === 0) return true;
  return blocked.check(address, family === 4 ? 'ipv4' : 'ipv6');
}

/**
 * Decides which addresses the platform may call. Private ones are refused, because an agent
 * that reads outside text could be talked into calling something inside your network.
 */
export class NetGuard {
  private readonly hosts = new Set<string>();
  private readonly ranges = new BlockList();

  constructor(allow: string[] = []) {
    for (const entry of allow) {
      const [address, bits] = entry.split('/');
      const family = isIP(address!);
      if (family === 0) this.hosts.add(entry.toLowerCase());
      else if (bits === undefined) this.ranges.addAddress(address!, family === 4 ? 'ipv4' : 'ipv6');
      else this.ranges.addSubnet(address!, Number(bits), family === 4 ? 'ipv4' : 'ipv6');
    }
  }

  allowsAddress(address: string): boolean {
    if (!isPrivate(address)) return true;
    const plain = embeddedV4(address) ?? address;
    const family = isIP(plain);
    return family !== 0 && this.ranges.check(plain, family === 4 ? 'ipv4' : 'ipv6');
  }

  private refuse(host: string): AppError {
    return new AppError('blocked_address', `${host} is a private address. Add it to ORCH_NET_ALLOW if agents may reach it`, 403);
  }

  /** Checks the part of an address that can be judged before looking the name up. */
  checkUrl(url: URL): void {
    if (url.protocol !== 'http:' && url.protocol !== 'https:') throw new AppError('blocked_address', `Only http and https addresses work, not ${url.protocol}`, 400);
    const host = url.hostname.replace(/^\[|\]$/g, '').toLowerCase();
    if (this.hosts.has(host) || this.hosts.has(url.host.toLowerCase())) return;
    if (isIP(host) && !this.allowsAddress(host)) throw this.refuse(host);
    if (!isIP(host) && (host === 'localhost' || host.endsWith('.localhost') || host.endsWith('.internal') || host.endsWith('.local'))) throw this.refuse(host);
  }

  /**
   * Used for the connection itself, so the address that was checked is the one that gets called.
   * Checking first and connecting later would let a name change in between.
   */
  readonly lookup: LookupFunction = (hostname, options, callback) => {
    dnsLookup(hostname, { ...options, all: true }, (error, addresses) => {
      if (error) return callback(error, '', 0);
      const trusted = this.hosts.has(hostname.toLowerCase());
      const usable = addresses.filter(({ address }) => trusted || this.allowsAddress(address));
      if (!usable.length) return callback(this.refuse(hostname) as NodeJS.ErrnoException, '', 0);
      if (options.all) return (callback as unknown as (e: null, a: typeof usable) => void)(null, usable);
      callback(null, usable[0]!.address, usable[0]!.family);
    });
  };
}
