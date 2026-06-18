// ref: https://github.com/hey-api/openapi-ts

import { defineConfig } from '@hey-api/openapi-ts';

export default defineConfig({
    input: 'http://localhost:10401/api/openapi.json',
    output: {
        path: 'app/openapi',
        lint: 'eslint',  // 生成後に ESLint を適用する
        case: 'preserve',  // 大元の大文字・小文字を保持する
    },
    plugins: [
        {
            name: '@hey-api/typescript',
            case: 'preserve',  // 大元の大文字・小文字を保持する
        },
        {
            name: '@hey-api/sdk',
            asClass: false,  // クラスではなく関数を生成する
        },
        {
            name: '@hey-api/client-axios',
            baseUrl: false,  // ここではベース URL を設定しない
            throwOnError: true,  // エラーが発生した場合にエラーをスローする
        },
    ],
});
