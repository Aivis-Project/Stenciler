import { HeroUIProvider } from '@heroui/react';
import {
    Links,
    Meta,
    Outlet,
    Scripts,
    ScrollRestoration,
    type MetaFunction,
} from '@remix-run/react';
import { type AxiosError } from 'axios';
import { useEffect } from 'react';

import Snackbar from '~/components/Snackbar';
import { SnackbarProvider, useSnackbar } from '~/contexts/snackbar';
import { client } from '~/openapi/client.gen';
import styles from '~/styles/global.scss?url';


type APIErrorResponse = {
    detail?: unknown;
};

async function buildAPIErrorMessage(error: AxiosError<APIErrorResponse | Blob>): Promise<string> {
    let responseData: APIErrorResponse | Blob | unknown = error.response?.data;

    // blob endpoint の失敗時は JSON エラーも Blob に包まれるため、detail を読む前に中身を戻す
    if (responseData instanceof Blob) {
        const text = await responseData.text();
        if (text.length > 0) {
            try {
                responseData = JSON.parse(text) as APIErrorResponse;
            } catch {
                return text;
            }
        }
    }

    const detail = typeof responseData === 'object' && responseData !== null && 'detail' in responseData
        ? responseData.detail
        : undefined;

    // FastAPI の validation error は配列で返るため、Snackbar で React child として壊れない文字列へ変換する
    if (Array.isArray(detail) === true) {
        return detail
            .map((item) => {
                if (typeof item === 'object' && item !== null && 'msg' in item && typeof item.msg === 'string') {
                    return item.msg;
                }
                return JSON.stringify(item);
            })
            .join(' / ');
    }

    // 独自 HTTPException は文字列 detail を返すので、そのままユーザーへ伝える
    if (typeof detail === 'string' && detail.length > 0) {
        return detail;
    }

    // 予期しない JSON でも通知 UI を壊さず、Axios の標準メッセージより情報が多ければそれを使う
    if (detail !== undefined && detail !== null) {
        return JSON.stringify(detail);
    }

    return error.message;
}

function AxiosInterceptor({ children }: { children: React.ReactNode }) {
    const { show } = useSnackbar();

    useEffect(() => {
        // SnackbarProvider の内側で interceptor を登録し、API エラーを新しい Snackbar に集約する
        const interceptor = client.instance.interceptors.response.use(
            (response) => response,
            async (error: AxiosError<APIErrorResponse | Blob>) => {
                show('error', await buildAPIErrorMessage(error));
                return Promise.reject(error);
            },
        );

        return () => {
            client.instance.interceptors.response.eject(interceptor);
        };
    }, [show]);

    return <>{children}</>;
}

export const meta: MetaFunction = () => {
    return [
        { title: 'Stenciler' },
        { name: 'viewport', content: 'width=device-width, initial-scale=1.0' },
        { name: 'color-scheme', content: 'dark' },
    ];
};

export function links() {
    return [
        { rel: 'stylesheet', href: styles },
    ];
}

export function HydrateFallback() {
    return (
        <html lang="ja" className="dark">
            <head>
                <Meta />
                <Links />
            </head>
            <body>
                <div className="flex min-h-screen items-center justify-center text-app-light">
                    Loading...
                </div>
                <Scripts />
            </body>
        </html>
    );
}

export default function App() {
    return (
        <html lang="ja" className="dark">
            <head>
                <Meta />
                <Links />
            </head>
            <body>
                <HeroUIProvider>
                    <SnackbarProvider>
                        <AxiosInterceptor>
                            <Outlet />
                            <Snackbar />
                            <ScrollRestoration />
                            <Scripts />
                        </AxiosInterceptor>
                    </SnackbarProvider>
                </HeroUIProvider>
            </body>
        </html>
    );
}
