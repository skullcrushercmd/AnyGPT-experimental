/**
 * Sends traces and metrics to an OpenTelemetry collector. The usual OTEL_* variables decide where and how.
 * Without an address nothing is loaded, and the trace page still works.
 */
export async function startTelemetry(options: { endpoint?: string; serviceName: string; version: string }): Promise<() => Promise<void>> {
  if (!options.endpoint) return async () => undefined;
  const env = process.env;
  env.OTEL_TRACES_EXPORTER ??= 'otlp';
  env.OTEL_METRICS_EXPORTER ??= 'otlp';
  env.OTEL_LOGS_EXPORTER ??= 'none';
  env.OTEL_EXPORTER_OTLP_PROTOCOL ??= 'http/protobuf';
  env.OTEL_METRIC_EXPORT_INTERVAL ??= '30000';
  env.OTEL_RESOURCE_ATTRIBUTES = [env.OTEL_RESOURCE_ATTRIBUTES, `service.version=${options.version}`].filter(Boolean).join(',');
  const { NodeSDK } = await import('@opentelemetry/sdk-node');
  const sdk = new NodeSDK({ serviceName: options.serviceName });
  sdk.start();
  return async () => {
    await Promise.race([sdk.shutdown().catch(() => undefined), new Promise((resolve) => setTimeout(resolve, 5_000).unref())]);
  };
}
