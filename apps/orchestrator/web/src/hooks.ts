import { useCallback, useLayoutEffect, useRef, useState as useRawState } from 'hono/jsx/dom';

/**
 * The hooks this page uses. They differ from the library's in two ways:
 *
 * - A value that arrives after its part of the page is gone is dropped. The library would draw that part again.
 * - Effects run right after drawing. The library waits for the next frame, which never comes in a tab in the background.
 */
export const useEffect = useLayoutEffect;
export { useCallback, useRef };

export function useState<T>(first: T | (() => T)): [T, (next: T | ((now: T) => T)) => void];
export function useState<T = undefined>(): [T | undefined, (next: T | undefined | ((now: T | undefined) => T | undefined)) => void];
export function useState(first?: unknown): [unknown, (next: unknown) => void] {
  const [value, set] = useRawState<unknown>(first);
  const gone = useRef(false);
  useLayoutEffect(() => {
    gone.current = false;
    return () => {
      gone.current = true;
    };
  }, []);
  const setIfThere = useCallback((next: unknown) => {
    if (!gone.current) set(next);
  }, []);
  return [value, setIfThere];
}
