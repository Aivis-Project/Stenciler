import { vitePlugin as remix } from '@remix-run/dev';
import { defineConfig } from 'vite';
import babel from 'vite-plugin-babel';
import tsconfigPaths from 'vite-tsconfig-paths';


export default defineConfig({
    define: {
        'process.env': {},  // ffmpeg.wasm 由来の依存が Node.js 前提の参照を持つため空オブジェクトで受ける
    },
    build: {
        // ffmpeg.wasm と DAW エディタ本体は依存が大きいため、AIVM-Generator と同じく警告閾値を緩和する
        chunkSizeWarningLimit: 3 * 1024,
    },
    server: {
        host: '0.0.0.0',
        port: 10400,
        strictPort: true,
        // 開発サーバーでは API リクエストをバックエンド (port 10401) にプロキシする
        // これにより yarn build せずにフロントエンドの変更を即座に反映できる
        proxy: {
            '/api': {
                target: 'http://localhost:10401',
                changeOrigin: true,
            },
        },
    },
    preview: {
        host: '0.0.0.0',
        port: 10400,
        strictPort: true,
    },
    plugins: [
        remix({
            ssr: false,
            buildDirectory: 'dist',
            ignoredRouteFiles: ['**/.*', '**/*.scss', '**/*.css'],
        }),
        tsconfigPaths(),

        // @preact/signals-react の Babel transform を有効化
        // TypeScript と JSX をパースするために preset-typescript と preset-react が必要
        // SSR ファイル (entry.server.tsx) は除外して、クライアントサイドのみ変換する
        // vite-plugin-babel 1.7.0 以降は include の既定値が JS/JSX に絞られるため、TSX も明示的に含める
        babel({
            include: /\.[jt]sx?$/,
            babelConfig: {
                presets: [
                    ['@babel/preset-typescript', { isTSX: true, allExtensions: true }],
                    ['@babel/preset-react', { runtime: 'automatic' }],
                ],
                plugins: [['module:@preact/signals-react-transform', { mode: 'manual' }]],
            },
            exclude: [/entry\.server\.tsx$/, /node_modules/],
        }),
    ],
    css: {
        modules: {
            localsConvention: 'camelCase',
        },
    },
    // ffmpeg.wasm は Vite の事前バンドル対象にすると実行時解決が壊れやすい
    // ref: https://github.com/ffmpegwasm/ffmpeg.wasm/issues/594
    optimizeDeps: {
        exclude: ['@ffmpeg/ffmpeg', '@ffmpeg/util'],
    },
});
