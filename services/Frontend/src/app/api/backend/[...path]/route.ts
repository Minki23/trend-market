import http from "http";
import https from "https";
import { NextRequest, NextResponse } from "next/server";

export const dynamic = "force-dynamic";
export const maxDuration = 86400;

function getBackendBaseUrl(): string {
  return (
    process.env.BACKEND_INTERNAL_URL ||
    process.env.NEXT_PUBLIC_API_URL ||
    "http://data-collection-service:8080"
  ).replace(/\/$/, "");
}

function requestWithoutTimeout(
  urlStr: string,
  method: string,
  headers: Record<string, string>,
  bodyText?: string
): Promise<{ status: number; contentType: string; body: string }> {
  return new Promise((resolve, reject) => {
    const parsedUrl = new URL(urlStr);
    const isHttps = parsedUrl.protocol === "https:";
    const transport = isHttps ? https : http;

    const reqHeaders: Record<string, string | number> = { ...headers };
    if (bodyText) {
      reqHeaders["Content-Length"] = Buffer.byteLength(bodyText, "utf-8");
    }

    const req = transport.request(
      parsedUrl,
      {
        method,
        headers: reqHeaders,
        timeout: 0,
      },
      (res) => {
        const chunks: Buffer[] = [];
        res.on("data", (chunk) => {
          chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
        });
        res.on("end", () => {
          const fullBody = Buffer.concat(chunks).toString("utf-8");
          const ct =
            (res.headers["content-type"] as string) ||
            "application/json; charset=utf-8";
          resolve({
            status: res.statusCode || 200,
            contentType: ct,
            body: fullBody,
          });
        });
      }
    );

    req.setTimeout(0);
    req.on("error", (err) => reject(err));

    if (bodyText) {
      req.write(bodyText, "utf-8");
    }
    req.end();
  });
}

async function proxyRequest(
  req: NextRequest,
  context: { params: { path: string[] } }
) {
  const pathSegments = context.params?.path || [];
  const subPath = pathSegments.join("/");
  const search = req.nextUrl.search || "";
  const targetUrl = `${getBackendBaseUrl()}/${subPath}${search}`;

  try {
    const headers: Record<string, string> = {};
    const contentType = req.headers.get("content-type");
    if (contentType) {
      headers["Content-Type"] = contentType;
    }

    let bodyText: string | undefined;
    if (req.method !== "GET" && req.method !== "HEAD") {
      const raw = await req.text();
      if (raw) {
        bodyText = raw;
      }
    }

    const resp = await requestWithoutTimeout(
      targetUrl,
      req.method,
      headers,
      bodyText
    );

    return new NextResponse(resp.body, {
      status: resp.status,
      headers: {
        "Content-Type": resp.contentType,
      },
    });
  } catch (err: any) {
    return NextResponse.json(
      {
        status: "error",
        error: `Backend proxy error (${targetUrl}): ${err?.message || String(err)}`,
      },
      { status: 502 }
    );
  }
}

export async function GET(
  req: NextRequest,
  context: { params: { path: string[] } }
) {
  return proxyRequest(req, context);
}

export async function POST(
  req: NextRequest,
  context: { params: { path: string[] } }
) {
  return proxyRequest(req, context);
}

export async function DELETE(
  req: NextRequest,
  context: { params: { path: string[] } }
) {
  return proxyRequest(req, context);
}
