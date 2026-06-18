import { HeroUIProvider } from '@heroui/react';
import {
    Links,
    Meta,
    Outlet,
    Scripts,
    ScrollRestoration,
    type MetaFunction,
} from '@remix-run/react';

import styles from '~/styles/global.scss?url';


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
                    <Outlet />
                    <ScrollRestoration />
                    <Scripts />
                </HeroUIProvider>
            </body>
        </html>
    );
}
