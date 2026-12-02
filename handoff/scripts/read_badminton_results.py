import asyncio
import qualia

async def main():
    result = await qualia.table('badminton-area-evaluation').read()
    for row in result['rows']:
        print(row)

asyncio.run(main())
