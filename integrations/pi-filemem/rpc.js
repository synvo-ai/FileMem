import http from "node:http";
import { readFileSync } from "node:fs";

export function compact(input) {
	return Object.fromEntries(Object.entries(input).filter(([, value]) => value !== undefined));
}

export function createRpc({ socketPath, tokenPath }) {
	return function rpc(operation, args, signal) {
		return new Promise((resolve, reject) => {
			let token;
			try {
				token = readFileSync(tokenPath, "utf8").trim();
			} catch (error) {
				reject(new Error(`cannot read ${tokenPath}: ${error.message}`));
				return;
			}
			const body = JSON.stringify({ operation, args });
			const request = http.request(
				{
					socketPath,
					path: "/api/v1/rpc",
					method: "POST",
					signal,
					headers: {
						host: "filemem.local",
						"content-type": "application/json",
						"content-length": Buffer.byteLength(body),
						authorization: `Bearer ${token}`,
					},
				},
				(response) => {
					let text = "";
					response.setEncoding("utf8");
					response.on("data", (chunk) => {
						text += chunk;
					});
					response.on("end", () => {
						let payload;
						try {
							payload = text ? JSON.parse(text) : {};
						} catch {
							reject(
								new Error(
									`invalid FileMem response (${response.statusCode}): ${text.slice(0, 200)}`,
								),
							);
							return;
						}
						if (response.statusCode !== 200 || payload.error) {
							const message = payload.error?.message || `HTTP ${response.statusCode}`;
							reject(new Error(message));
							return;
						}
						resolve(payload);
					});
				},
			);
			request.on("error", reject);
			request.end(body);
		});
	};
}
