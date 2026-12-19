/** @type {import('next').NextConfig} */
const isExport = process.env.NEXT_EXPORT === "1";

const nextConfig = isExport
  ? {
      output: "export",
      images: { unoptimized: true },
    }
  : {
      async rewrites() {
        const backend = process.env.BACKEND_URL || "http://127.0.0.1:8000";
        return [
          {
            source: "/api/:path*",
            destination: `${backend}/api/:path*`,
          },
        ];
      },
    };

export default nextConfig;
