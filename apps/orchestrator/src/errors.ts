/** An error whose message is safe to show to the caller. */
export class AppError extends Error {
  readonly code: string;
  readonly status: number;
  readonly details?: unknown;

  constructor(code: string, message: string, status = 400, details?: unknown) {
    super(message);
    this.name = 'AppError';
    this.code = code;
    this.status = status;
    this.details = details;
  }
}

export const notFound = (what: string) => new AppError('not_found', `${what} was not found`, 404);
export const conflict = (message: string) => new AppError('conflict', message, 409);
export const invalid = (message: string, details?: unknown) => new AppError('invalid_request', message, 400, details);

/** A run hit one of its limits. Never retried. */
export class LimitError extends AppError {
  constructor(message: string) {
    super('limit_exceeded', message, 422);
    this.name = 'LimitError';
  }
}

/** The run was cancelled by a person. */
export class CancelledError extends AppError {
  constructor(message = 'The run was cancelled') {
    super('cancelled', message, 409);
    this.name = 'CancelledError';
  }
}

/** This worker no longer owns the run, so it must stop without writing a result. */
export class LeaseLostError extends Error {
  constructor(runId: string) {
    super(`Lost the lease on run ${runId}`);
    this.name = 'LeaseLostError';
  }
}

export function errorMessage(error: unknown): string {
  if (error instanceof Error) return error.message;
  return typeof error === 'string' ? error : JSON.stringify(error);
}

export function errorCode(error: unknown): string {
  if (error instanceof AppError) return error.code;
  if (error instanceof Error && error.name && error.name !== 'Error') return error.name;
  return 'internal_error';
}
